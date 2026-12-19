# syntax=docker/dockerfile:1
FROM python:3.12-slim

# Build switch: "cu124" (RTX 3050 CUDA GPU) or "cpu" (lightweight CPU-only)
ARG PYTORCH_VARIANT=cu124

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    NUMEXPR_NUM_THREADS=2 \
    DEEPFAKE_DEVICE=auto \
    MAX_CONCURRENT_INFERENCES=1

WORKDIR /app

# 1. Install PyTorch and TorchVision first so Docker caches this heavy layer across code edits
RUN pip install --no-cache-dir \
    torch==2.6.0 \
    torchvision==0.21.0 \
    --index-url "https://download.pytorch.org/whl/${PYTORCH_VARIANT}"

# 2. Install web server and vision helper packages
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# 3. Install facenet-pytorch without downgrading tested torch, Pillow, or NumPy versions
RUN pip install --no-cache-dir --no-deps facenet-pytorch==2.6.0

# 4. Copy only runtime code (checkpoints are mounted read-only at runtime to save 1.90 GB SSD)
COPY backend ./backend
COPY frontend ./frontend
COPY image_model/image_deepfake_model.py ./image_model/image_deepfake_model.py
RUN mkdir -p /app/image_model/checkpoints

# Run as a non-root user for container security
RUN adduser --disabled-password --gecos "" appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

# Use --workers 1 so only a single copy of the 1.90 GB model loads into RAM/VRAM
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
