# Chatbox RAG trên Windows

Ứng dụng hỏi đáp tài liệu (`.md`, `.pdf`, `.doc`, `.docx`) với **FastAPI**, **SQLite Vector Store**, **Recursive + Section-aware Chunking**, **Multilingual E5 Embeddings (`intfloat/multilingual-e5-small`)** và **Groq LLM API**.

## 1. Chuẩn bị

- Cài Git và Python 3.11 trở lên.
- Tạo API Key tại [Groq Console](https://console.groq.com/).
- Nếu cần đọc PDF scan, cài Tesseract OCR với dữ liệu ngôn ngữ `vie` và `eng`.
- Nếu cần đọc tệp Word `.doc` cũ, cài LibreOffice.

## 2. Cấu hình môi trường

Sao chép `.env.example` thành `.env` và điền `GROQ_API_KEY`:

```powershell
Copy-Item .env.example .env
```

Các biến cấu hình trong `.env`:

- `GROQ_API_KEY`: khóa API Groq (bắt buộc).
- `GROQ_MODEL`: mô hình sinh câu trả lời (mặc định `openai/gpt-oss-20b`).
- `EMBEDDING_MODEL`: mô hình embedding họ E5 (mặc định `intfloat/multilingual-e5-small`).

## 3. Cài thư viện

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 4. Chạy ứng dụng

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Giữ PowerShell mở và truy cập [http://127.0.0.1:8000](http://127.0.0.1:8000).

## 5. Chạy kiểm thử

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## 6. Chạy nhanh với Docker (khuyên dùng)

Mở Docker Desktop, đảm bảo đã có tệp `.env`, sau đó chỉ cần chạy:

- **Chạy ứng dụng** (tự reload khi sửa code, kèm sẵn Tesseract OCR & LibreOffice):
  ```powershell
  docker compose up
  ```
- **Chạy toàn bộ kiểm thử**:
  ```powershell
  docker compose run --rm test
  ```
- **Build lại image khi đổi `requirements.txt` hoặc `Dockerfile`**:
  ```powershell
  docker compose build
  ```

