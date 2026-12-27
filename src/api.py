"""Local FastAPI application for the Tea Leaf AI project."""
from __future__ import annotations

import base64
from contextlib import asynccontextmanager
from io import BytesIO
import gc
import os
import hashlib
from collections import OrderedDict
import json
import threading
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import gaussian_blur

from .common import DEVICE, ROOT, build_model, normalize, to_array


CLASS_INFO = [
    {"id": "Healthy", "name": "健康葉片", "short": "健康", "description": "葉片整體呈綠色，沒有明顯病斑或缺損。"},
    {"id": "RedSpider", "name": "紅蜘蛛危害", "short": "紅蜘蛛", "description": "葉片可能出現細小斑點、褪色或受害痕跡。"},
    {"id": "Skeletonization", "name": "葉片骨骼化損傷", "short": "骨骼化", "description": "葉肉受損，葉脈或葉片輪廓較明顯。"},
    {"id": "Sun_lightScorching", "name": "日照灼傷", "short": "日照灼傷", "description": "葉片可能出現褐化、乾焦或局部灼傷。"},
]
SEED = 42
MEMBERS = [
    ("mobilenetv2", "C_bg"),
    ("resnet50", "D_ft_bg"),
    ("efficientnetb0", "EffNet_bg"),
]
ARCHITECTURE_NAMES = {
    "mobilenetv2": "MobileNetV2",
    "resnet50": "ResNet50",
    "efficientnetb0": "EfficientNet-B0",
}
VARIANT_LABELS = {
    "mobilenetv2": {"original": "微調最後 5 層", "depth": "微調全部層"},
    "resnet50": {"original": "微調最後 1 階段", "depth": "微調最後 3 階段"},
    "efficientnetb0": {"original": "微調最後 3 層", "depth": "微調最後 7 層"},
}
PROFILES = {
    "baseline": {
        "name": "A｜原設定集成",
        "description": "三種架構各一個背景替換模型，使用原設定微調深度。",
        "runs": ["models/runs"],
        "reference": {"test_accuracy": 0.883, "synthetic_accuracy": 0.938, "external_accuracy": 0.615},
    },
    "balanced": {
        "name": "A+B｜兩種層數合併",
        "description": "三種架構各合併原設定與選定微調深度的背景替換模型，共六個模型。",
        "runs": ["models/runs", "models/runs_depth"],
        "reference": {"test_accuracy": 0.915, "synthetic_accuracy": 0.900, "external_accuracy": 0.640},
    },
}
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 30_000_000


def _softmax_np(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class InferenceEngine:
    """Runs seed-42 ensembles and keeps a bounded LRU of loaded checkpoints."""

    def __init__(self) -> None:
        self.profile_members: dict[str, list[tuple[str, str]]] = {}
        self.calibration: dict[str, dict[str, float]] = {}
        self.lock = threading.RLock()
        self.probability_cache = OrderedDict()
        self.loaded_models: OrderedDict[str, torch.nn.Module] = OrderedDict()
        self.model_cache_size = min(2 * len(MEMBERS), max(0, int(os.environ.get("TEA_MODEL_CACHE_SIZE", "6"))))
        if DEVICE == "cpu":
            torch.set_num_threads(max(1, int(os.environ.get("TEA_TORCH_THREADS", "1"))))
        self._load_models()
        self._load_validation_calibration()

    @staticmethod
    def _key(run_dir: str, variant: str) -> str:
        return f"{run_dir}/{variant}_s{SEED}"

    def _load_models(self) -> None:
        for profile_id, profile in PROFILES.items():
            selected: list[tuple[str, str]] = []
            for run_dir in profile["runs"]:
                for arch, variant in MEMBERS:
                    key = self._key(run_dir, variant)
                    selected.append((key, arch))
                    checkpoint_dir = ROOT / key
                    model_path = checkpoint_dir / "model.pt"
                    if not model_path.is_file():
                        raise RuntimeError(f"缺少模型檔案：{model_path.relative_to(ROOT)}")
            self.profile_members[profile_id] = selected

    @staticmethod
    def _load_model(key: str, architecture: str) -> torch.nn.Module:
        """Memory-map a checkpoint without holding a second copy of its parameters."""
        model_path = ROOT / key / "model.pt"
        if DEVICE == "cpu":
            # Construct on meta so model initialization doesn't allocate a duplicate
            # parameter set before the memory-mapped checkpoint is attached.
            with torch.device("meta"):
                model = build_model(architecture)
            state = torch.load(
                model_path,
                map_location="cpu",
                weights_only=True,
                mmap=True,
            )
            model.load_state_dict(state, assign=True)
        else:
            model = build_model(architecture).to(DEVICE)
            state = torch.load(
                model_path,
                map_location=DEVICE,
                weights_only=True,
                mmap=True,
            )
            model.load_state_dict(state)
        del state
        model.eval()
        return model

    def _get_model(self, key: str, architecture: str) -> torch.nn.Module:
        """Reuse loaded weights between requests while respecting the cache limit."""
        if key in self.loaded_models:
            self.loaded_models.move_to_end(key)
            return self.loaded_models[key]

        model = self._load_model(key, architecture)
        if self.model_cache_size:
            self.loaded_models[key] = model
            if len(self.loaded_models) > self.model_cache_size:
                self.loaded_models.popitem(last=False)
                gc.collect()
        return model

    def _load_validation_calibration(self) -> None:
        """Load calibration values generated from each profile's validation ensemble."""
        path = ROOT / "低信心門檻.json"
        try:
            artifact = json.loads(path.read_text(encoding="utf-8"))
            if artifact.get("format_version") != 1:
                raise ValueError("不支援的格式版本")
            profiles = artifact["profiles"]
            for profile_id, members in self.profile_members.items():
                entry = profiles[profile_id]
                expected_members = [
                    {"key": key, "architecture": architecture}
                    for key, architecture in members
                ]
                if entry["member_models"] != expected_members:
                    raise ValueError(f"{profile_id} 的模型清單與門檻檔不一致")
                temperature = float(entry["temperature"])
                threshold = float(entry["threshold"])
                if not (0.2 <= temperature <= 8.0 and 0.0 <= threshold <= 1.0):
                    raise ValueError(f"{profile_id} 的校正值超出範圍")
                self.calibration[profile_id] = {
                    "temperature": temperature,
                    "threshold": threshold,
                }
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"無法讀取驗證集信心門檻檔 {path.name}: {exc}") from exc

    @staticmethod
    def _transform(image: Image.Image, brightness: float, blur_sigma: float) -> torch.Tensor:
        rgb = image.convert("RGB")
        resized = Image.fromarray(to_array(rgb))
        if brightness != 1.0:
            resized = ImageEnhance.Brightness(resized).enhance(brightness)
        pixels = np.asarray(resized).copy()
        x = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).to(DEVICE).float() / 255.0
        if blur_sigma > 0:
            kernel = 2 * int(np.ceil(3 * blur_sigma)) + 1
            x = gaussian_blur(x, [kernel, kernel], [blur_sigma, blur_sigma])
        return x

    def predict(self, image: Image.Image, profile_id: str, brightness: float, blur_sigma: float, explain: bool) -> dict:
        if profile_id not in self.profile_members:
            raise ValueError("找不到指定的模型組合。")
        x = self._transform(image, brightness, blur_sigma)
        member_probabilities = []
        maps = []
        normalized = normalize(x)
        fingerprint = hashlib.sha256(x.detach().cpu().numpy().tobytes()).digest()
        with self.lock:
            for key, architecture in self.profile_members[profile_id]:
                cache_key = (fingerprint, key)
                if not explain and cache_key in self.probability_cache:
                    self.probability_cache.move_to_end(cache_key)
                    member_probabilities.append(self.probability_cache[cache_key])
                    continue
                model = self._get_model(key, architecture)
                with torch.inference_mode():
                    logits = model(normalized)
                    probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy().copy()
                self.probability_cache[cache_key] = probabilities
                self.probability_cache.move_to_end(cache_key)
                while len(self.probability_cache) > 256:
                    self.probability_cache.popitem(last=False)
                member_probabilities.append(probabilities)
                if explain:
                    model_class_index = int(np.argmax(probabilities))
                    maps.append({
                        "architecture": architecture,
                        "architecture_name": ARCHITECTURE_NAMES[architecture],
                        "variant_label": VARIANT_LABELS[architecture]["depth" if "/models/runs_depth/" in f"/{key}/" else "original"],
                        "prediction": CLASS_INFO[model_class_index],
                        "probability": float(probabilities[model_class_index]),
                        "image": self._make_gradcam(
                            model, x, model_class_index, image, architecture
                        ),
                    })
                del logits, model
                if self.model_cache_size == 0:
                    gc.collect()
            raw_prob = np.mean(member_probabilities, axis=0)
        calibration = self.calibration[profile_id]
        calibrated = _softmax_np(np.log(np.maximum(raw_prob[None, :], 1e-12)) / calibration["temperature"])[0]
        ranked = np.argsort(-calibrated)
        best_index = int(ranked[0])
        confidence = float(calibrated[best_index])
        accepted = confidence >= calibration["threshold"]
        result = {
            "profile": profile_id,
            "profile_name": PROFILES[profile_id]["name"],
            "prediction": CLASS_INFO[best_index],
            "confidence": confidence,
            "threshold": calibration["threshold"],
            "temperature": calibration["temperature"],
            "accepted": accepted,
            "status": "accepted" if accepted else "review",
            "status_text": "可參考" if accepted else "低信心，請人工確認",
            "top2": [CLASS_INFO[int(i)] | {"probability": float(calibrated[i])} for i in ranked[:2]],
            "probabilities": [
                CLASS_INFO[i] | {"probability": float(calibrated[i])}
                for i in range(len(CLASS_INFO))
            ],
            "model_count": len(self.profile_members[profile_id]),
            "seed": SEED,
            "brightness": brightness,
            "blur_sigma": blur_sigma,
            "image_size": {"width": image.width, "height": image.height},
            "quality_warning": "原圖短邊小於 224 像素，細微徵狀可能不清楚。" if min(image.size) < 224 else None,
            "notice": "此模型只訓練辨識四種茶樹葉片狀況；非茶樹葉片或不同拍攝環境仍可能被高信心誤判。結果需由人員覆核，不是病蟲害診斷。",
        }
        if explain:
            result["gradcam_maps"] = maps
            result["gradcam_caption"] = "各圖呈現對應模型自身最高分的類別關注區域。熱區是線索，不代表模型理解病因。"
        else:
            result["gradcam_maps"] = []
            result["gradcam_caption"] = None
        return result

    @staticmethod
    def _make_gradcam(
        model: torch.nn.Module,
        x: torch.Tensor,
        class_index: int,
        source_image: Image.Image,
        architecture: str,
    ) -> str:
        activations: dict[str, torch.Tensor] = {}
        if architecture == "resnet50":
            layer = model.layer4[-1]
        else:
            layer = model.features[-1]
        hook = layer.register_forward_hook(lambda _module, _inputs, output: activations.update({"value": output}))
        try:
            model.eval()
            with torch.enable_grad():
                logits = model(normalize(x.clone()))
                activation = activations["value"]
                gradient = torch.autograd.grad(logits[0, class_index], activation)[0]
                weights = gradient.mean(dim=(2, 3), keepdim=True)
                cam = F.relu((weights * activation).sum(dim=1, keepdim=True))
                cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
                cam = cam / cam.max().clamp_min(1e-8)
                heat = cam.detach().cpu().numpy()
        finally:
            hook.remove()
        preview = source_image.convert("RGB").copy()
        preview.thumbnail((768, 768), Image.Resampling.LANCZOS)
        width, height = preview.size
        heat_img = Image.fromarray((heat * 255).astype(np.uint8)).resize((width, height), Image.Resampling.BILINEAR)
        # A compact red-yellow overlay keeps the underlying leaf visible.
        heat_array = np.asarray(heat_img, dtype=np.float32) / 255.0
        base = np.asarray(preview, dtype=np.float32)
        color = np.stack([np.clip(2 * heat_array, 0, 1), np.clip(2 * heat_array - 0.5, 0, 1), np.zeros_like(heat_array)], axis=-1) * 255
        alpha = (heat_array[..., None] * 0.52).astype(np.float32)
        overlay = np.clip(base * (1 - alpha) + color * alpha, 0, 255).astype(np.uint8)
        out = Image.fromarray(overlay)
        buffer = BytesIO()
        out.save(buffer, format="PNG", compress_level=1)
        return base64.b64encode(buffer.getvalue()).decode("ascii")


@asynccontextmanager
async def lifespan(application: FastAPI):
    try:
        application.state.engine = InferenceEngine()
    except Exception as exc:
        raise RuntimeError(f"系統啟動失敗：{exc}") from exc
    yield


app = FastAPI(
    title="Tea Leaf AI｜茶樹葉片辨識",
    description="B09 茶樹葉片四類影像辨識與穩健性展示系統。",
    version="1.0.0",
    lifespan=lifespan,
)
STATIC = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health() -> dict:
    engine = getattr(app.state, "engine", None)
    return {"status": "ready" if engine else "loading", "device": DEVICE, "profiles_loaded": len(engine.profile_members) if engine else 0}


@app.get("/api/info")
def info() -> dict:
    return {
        "classes": CLASS_INFO,
        "profiles": [
            {
                "id": profile_id,
                "name": profile["name"],
                "description": profile["description"],
                "model_count": len(profile["runs"]) * len(MEMBERS),
                "reference": profile["reference"],
            }
            for profile_id, profile in PROFILES.items()
        ],
        "benchmarks": [
            {"name": "TeaLeaf-4 正式測試（471 張白底真實照片）", "baseline": 0.883, "balanced": 0.915, "note": "三個種子平均；不是每張上傳照片的保證。"},
            {"name": "E5 AI 合成情境壓力測試（160 張）", "baseline": 0.938, "balanced": 0.900, "note": "合成圖，不是真實茶園成績。"},
            {"name": "E9 跨資料集（1,873 張、三類）", "baseline": 0.615, "balanced": 0.640, "note": "資料集標籤雜訊高、沒有骨骼化類別，只能參考。"},
        ],
        "sources": [
            {"name": "TeaLeaf-4 v2", "citation": "Partho, P. G., Miah, M. L., & Islam, M. M. (2026). TeaLeaf-4: A curated tea leaf image dataset for classification of four leaf conditions (Version 2). CC BY 4.0.", "url": "https://doi.org/10.17632/jwc8k4997r.2"},
            {"name": "Tea Leaf Diseases Dataset", "citation": "Khan, R., Miah, M. L., & Mojumdar, M. U. (2024). Tea Leaf Diseases Dataset: Towards Accurate Field Diagnosis Using Image-Based Detection (Version 1). CC BY 4.0.", "url": "https://doi.org/10.17632/mkzyfj8bkj.1"},
        ],
        "limitations": [
            "訓練資料中的 TeaLeaf-4 影像已去背並統一白底；實際拍攝環境可能不同。",
            "合成情境測試使用 AI 生成照片，不能當成真實茶園表現。",
            "跨資料集測試標籤可能有誤，而且沒有骨骼化類別。",
            "低信心門檻只在驗證集校正；它無法保證找出非茶樹或未知病害。",
        ],
    }


@app.post("/api/predict")
async def predict(
    file: UploadFile = File(...),
    profile: str = Form("balanced"),
    brightness: float = Form(1.0),
    blur_sigma: float = Form(0.0),
    explain: bool = Form(False),
) -> dict:
    if profile not in PROFILES:
        raise HTTPException(status_code=422, detail="請選擇有效的模型組合。")
    if not (0.3 <= brightness <= 2.0):
        raise HTTPException(status_code=422, detail="亮度倍率需介於 0.3 到 2.0。")
    if not (0.0 <= blur_sigma <= 4.0):
        raise HTTPException(status_code=422, detail="模糊強度需介於 0 到 4。")
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="圖片超過 12 MB，請縮小後再上傳。")
    try:
        image = Image.open(BytesIO(content))
        image.load()
        if image.format not in {"JPEG", "PNG", "WEBP"}:
            raise HTTPException(status_code=415, detail="目前支援 JPG、PNG、WEBP 圖片。")
        image = ImageOps.exif_transpose(image).convert("RGB")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail="無法讀取圖片，請確認檔案完整。") from exc
    if min(image.size) < 32:
        raise HTTPException(status_code=422, detail="圖片尺寸太小，請使用短邊至少 32 像素的照片。")
    engine = getattr(app.state, "engine", None)
    if engine is None:
        raise HTTPException(status_code=503, detail="模型仍在載入，請稍後再試。")
    try:
        return await run_in_threadpool(engine.predict, image, profile, brightness, blur_sigma, explain)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"影像分析失敗：{exc}") from exc
