# Backend FastAPI (modules/server) cho bản deploy chạy CPU (amd64 hoặc ARM như Oracle Ampere).
# Build từ thư mục gốc repo: docker build -f modules/server/Dockerfile .
FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# torch bản CPU (nhẹ hơn nhiều so với bản CUDA mặc định trên PyPI).
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements-server.txt .
RUN pip install --no-cache-dir -r requirements-server.txt

COPY modules ./modules
COPY data ./data
COPY models ./models

ENV PYTHONUNBUFFERED=1
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=600s --retries=3 \
    CMD curl -fsS http://localhost:8080/health || exit 1

# Một worker: luồng /live/stream và cache giữ trong bộ nhớ tiến trình, model nạp một lần.
CMD ["uvicorn", "modules.server.app:app", "--host", "0.0.0.0", "--port", "8080", \
     "--proxy-headers", "--forwarded-allow-ips", "*"]
