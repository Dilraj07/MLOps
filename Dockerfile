FROM python:3.11-slim

WORKDIR /app

# Install lightweight CPU-only PyTorch first to avoid 2.5GB CUDA download & memory crash
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
# Install requirements excluding citylearn's conflicting sub-dependencies, then install citylearn cleanly
RUN grep -v "citylearn" requirements.txt > req_filtered.txt && \
    pip install --no-cache-dir -r req_filtered.txt && \
    pip install --no-cache-dir --no-deps citylearn==3.0.2 && \
    pip install --no-cache-dir "pyarrow==15.0.2" && \
    rm req_filtered.txt

# Copy application source code
COPY src/ src/
COPY configs/ configs/
COPY params.yaml .
COPY app.py .

# Models, data, and reports are mounted as volumes at runtime (see docker-compose.yml)
# Create empty directories so the app doesn't crash if volumes aren't mounted
RUN mkdir -p models data/raw data/processed reports/figures reports/experiments

EXPOSE 8000 8501

CMD ["uvicorn", "src.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]
