"""資料載入、模型定義與共用函式。"""
import csv
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import efficientnet_b0, mobilenet_v2, resnet50

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
RUNS = ROOT / os.environ.get("TEA_RUNS", "models/runs")  # 選定微調深度後的整組模型放在 models/runs_depth
CLASSES = ["Healthy", "RedSpider", "Skeletonization", "Sun_lightScorching"]
SIZE = 224
# 測試結果的輸出位置。第一輪結果保留在 results/test 與 results/figures，不覆蓋。
RESULTS = ROOT / "results" / os.environ.get("TEA_RESULTS", "完整對照")
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_array(im):
    return np.asarray(im.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR))


def load_split(split, percent=70):
    """回傳 (影像 uint8 NCHW, 標籤, 檔名)。percent 只影響訓練集（E7）。"""
    rows = [r for r in csv.DictReader(open(PROC / "splits.csv")) if r["split"] == split and not r["excluded"]]
    if split == "train" and percent < 70:
        keep = {r["image"] for r in csv.DictReader(open(PROC / "e7_subsets.csv")) if int(r["min_percent"]) <= percent}
        rows = [r for r in rows if r["image"] in keep]
    cache = PROC / f"cache_{split}_{SIZE}.npz"
    if not cache.exists():
        names = [r["image"] for r in csv.DictReader(open(PROC / "splits.csv")) if r["split"] == split and not r["excluded"]]
        np.savez(cache, names=np.array(names), x=np.stack([to_array(Image.open(PROC / "images512" / n)) for n in names]))
    z = np.load(cache)
    pos = {n: i for i, n in enumerate(z["names"])}
    x = z["x"][[pos[r["image"]] for r in rows]]
    y = torch.tensor([CLASSES.index(r["label"]) for r in rows])
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous(), y, [r["image"] for r in rows]


def normalize(x):
    """x: 0–1 的 float NCHW。"""
    return (x - MEAN.to(x.device)) / STD.to(x.device)


class SimpleCNN(nn.Module):
    def __init__(self, n=4):
        super().__init__()
        layers, c = [], 3
        for o in (32, 64, 128, 256):
            layers += [nn.Conv2d(c, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]
            c = o
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(c, n))

    def forward(self, x):
        return self.classifier(self.features(x).mean((2, 3)))


def build_model(arch, pretrained=False):
    if arch == "simplecnn":
        return SimpleCNN()
    ctor, f = {"mobilenetv2": (mobilenet_v2, "mobilenet_v2-7ebf99e0.pth"),
               "resnet50": (resnet50, "resnet50-11ad3fa6.pth"),
               "efficientnetb0": (efficientnet_b0, "efficientnet_b0_rwightman-7f5810bc.pth")}[arch]
    m = ctor()
    if pretrained:
        m.load_state_dict(torch.load(ROOT / "models/pretrained" / f, weights_only=True))
    if arch in ("mobilenetv2", "efficientnetb0"):
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 4)
    else:
        m.fc = nn.Linear(m.fc.in_features, 4)
    return m


@torch.no_grad()
def predict(model, x, batch=64, transform=None):
    """x 為 uint8 張量，回傳 CPU 上的 logits。"""
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        b = x[i:i + batch].to(DEVICE).float() / 255
        out.append(model(normalize(transform(b) if transform else b)).float().cpu())
    return torch.cat(out)
