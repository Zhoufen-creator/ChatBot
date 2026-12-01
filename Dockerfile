FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface \
    CHATBOX_DATA_DIR=/app/data

WORKDIR /app

# Cài đặt Tesseract OCR (vie + eng) cho PDF scan và LibreOffice headless cho tệp .doc cũ.
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-vie \
    tesseract-ocr-eng \
    libreoffice-writer \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Cài PyTorch bản CPU trước để tránh kéo gói CUDA nặng khi chạy Docker thông thường.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY demo ./demo
COPY tests ./tests

RUN mkdir -p /app/data /cache/huggingface

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/version', timeout=3)" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
