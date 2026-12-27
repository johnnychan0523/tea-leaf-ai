FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    TEA_MODEL_CACHE_SIZE=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Use CPU-only PyTorch wheels so the hosted image does not include CUDA runtime libraries.
RUN python -m pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    torch==2.9.1 torchvision==0.24.1

COPY requirements-deploy.txt ./requirements-deploy.txt
RUN python -m pip install --no-cache-dir -r requirements-deploy.txt

COPY src/ ./src/
COPY 低信心門檻.json ./低信心門檻.json
COPY models/runs/C_bg_s42/model.pt ./models/runs/C_bg_s42/model.pt
COPY models/runs/D_ft_bg_s42/model.pt ./models/runs/D_ft_bg_s42/model.pt
COPY models/runs/EffNet_bg_s42/model.pt ./models/runs/EffNet_bg_s42/model.pt
COPY models/runs_depth/C_bg_s42/model.pt ./models/runs_depth/C_bg_s42/model.pt
COPY models/runs_depth/D_ft_bg_s42/model.pt ./models/runs_depth/D_ft_bg_s42/model.pt
COPY models/runs_depth/EffNet_bg_s42/model.pt ./models/runs_depth/EffNet_bg_s42/model.pt

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=3 \
    CMD python -c "import json,urllib.request; r=urllib.request.urlopen('http://127.0.0.1:8000/api/health',timeout=4); assert json.load(r)['status']=='ready'" || exit 1

CMD ["sh", "-c", "uvicorn src.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
