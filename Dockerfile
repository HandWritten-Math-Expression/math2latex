# syntax=docker/dockerfile:1
FROM python:3.11-slim AS base

# 1. Install system runtime libraries (GL, C runtime, curl)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 2. Install PyTorch CPU and NumPy <2 (keeps image slim, avoids NumPy 2.x C-API incompatibility)
RUN pip install --no-cache-dir \
    "numpy>=1.24.0,<2.0.0" \
    torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cpu

# 3. Install remaining application dependencies
COPY backend/requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# 4. Copy source code & assets
COPY model/ model/
COPY data/ data/
COPY backend/ backend/
COPY frontend/ frontend/
COPY configs/ configs/

# Copy trained model checkpoint & cached vocabulary
COPY checkpoints/best.pt checkpoints/best.pt
COPY data/cached/vocab.json data/cached/vocab.json

# 5. Dedicated non-root user for container security
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

# Standard port configuration (Hugging Face Spaces expects 7860, Cloud Run overrides via PORT)
ENV PORT=7860
ENV TORCH_NUM_THREADS=2
ENV CONCURRENT_WORKERS=2
ENV SOLVER_TIMEOUT_SECONDS=3.5
ENV CHECKPOINT_PATH=checkpoints/best.pt
ENV MOCK_MODEL=0

EXPOSE 7860

CMD ["sh", "-c", "uvicorn backend.app:app --host 0.0.0.0 --port ${PORT} --workers 1"]
