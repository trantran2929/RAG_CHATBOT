FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl build-essential gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-ingestion.txt .

# Để trống: torch từ PyPI (bản CUDA, như cũ). Máy không GPU (deploy/): truyền
# --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu để image nhẹ hơn.
ARG TORCH_INDEX_URL=""
RUN pip install --no-cache-dir --upgrade pip \
    && if [ -n "$TORCH_INDEX_URL" ]; then pip install --no-cache-dir torch --index-url "$TORCH_INDEX_URL"; fi \
    && pip install --no-cache-dir -r requirements-ingestion.txt \
    && pip install --no-cache-dir accelerate

COPY . .

CMD ["python", "-m", "modules.ingestion.scheduler"]
