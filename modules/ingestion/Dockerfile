FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl build-essential gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-ingestion.txt .

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-ingestion.txt \
    && pip install --no-cache-dir accelerate

COPY . .

CMD ["python", "-m", "modules.ingestion.scheduler"]
