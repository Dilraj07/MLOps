FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    SERVE_HOST=0.0.0.0 \
    SERVE_PORT=8000

WORKDIR /app

# Install security updates and curl for healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install pinned dependencies
# 1. Install CPU-only PyTorch first to prevent 5GB+ CUDA bloat
# 2. Install citylearn with --no-deps to avoid openstudio/eppy/torchvision transitive bloat per AGENTS.md Table 2.1
# 3. Pin Starlette to <0.39.0 for FastAPI compatibility
# 4. Install remaining requirements from requirements.txt
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir "numpy==1.26.4" torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir --no-deps "citylearn==3.0.2" && \
    pip install --no-cache-dir "starlette<0.39.0,>=0.38.2" && \
    pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Copy source tree and configuration
COPY src/ src/
COPY configs/ configs/
COPY params.yaml .
# Dashboard assets and the model registry. In CD the Production weights are downloaded
# from W&B into models/ before the build; without them the API falls back to its bootstrap model.
COPY static/ static/
COPY models/ models/

# Create unprivileged production user and ensure operational directories exist
RUN mkdir -p /app/models /app/reports /app/data /app/configs /app/logs && \
    (groupadd -g 1000 -r appuser || groupadd -r appuser) && \
    (useradd -u 1000 -r -g appuser -d /app -s /sbin/nologin appuser || useradd -r -g appuser -d /app -s /sbin/nologin appuser) && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/ready')" || exit 1

CMD ["uvicorn", "src.serving.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--proxy-headers", "--forwarded-allow-ips", "*"]
