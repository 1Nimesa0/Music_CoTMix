# syntax=docker/dockerfile:1
FROM python:3.11-slim

LABEL maintainer="Music CoTMix AI Team" \
      description="Production ONNX Runtime Docker Image for Cross-Environment Music Genre Recognition API" \
      version="2.0.0"

# Install minimal system audio libraries for librosa & soundfile
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install lean ONNX Runtime production dependencies (no PyTorch/timm bloat)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy serving app, ONNX model artifact, and 10 demo audio samples (~9 MB instead of 1.9 GB)
COPY app/ ./app/
COPY configs/ ./configs/
COPY models/checkpoints/efficientat.onnx ./models/checkpoints/
COPY models/checkpoints/efficientat.meta.json ./models/checkpoints/
COPY models/checkpoints/efficientat.filters.npz ./models/checkpoints/
COPY data/demo_samples/ ./data/demo_samples/

ENV PORT=8000 \
    BACKBONE=efficientat \
    MODEL_PATH=models/checkpoints/efficientat.onnx \
    DEVICE=cpu \
    ORT_THREADS=2 \
    CONFIDENCE_THRESHOLD=0.75 \
    UNCERTAIN_THRESHOLD=0.45 \
    PYTHONUNBUFFERED=1

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:${PORT}/health || exit 1

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --workers 1"]
