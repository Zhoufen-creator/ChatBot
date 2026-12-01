import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_DIR / ".env")

GROQ_API_URL = os.getenv("GROQ_API_URL", "https://api.groq.com/openai/v1/chat/completions")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
GROQ_TIMEOUT_SECONDS = int(os.getenv("GROQ_TIMEOUT_SECONDS", "120"))

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
CHUNK_MAX_CHARS = int(os.getenv("CHUNK_MAX_CHARS", "800"))
CHUNK_OVERLAP_CHARS = int(os.getenv("CHUNK_OVERLAP_CHARS", "100"))

TOP_K_SINGLE = int(os.getenv("TOP_K_SINGLE", "5"))
TOP_K_MULTI = int(os.getenv("TOP_K_MULTI", "8"))
MAX_FILES = int(os.getenv("MAX_FILES", "4"))
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_TEXT_CHARS = 250_000
MAX_PDF_PAGES = 60

RETRIEVAL_VERSION = "e5-recursive-2"
EXTRACTION_VERSION = "extraction-5"
PDF_EXTRACTION_VERSION = "extraction-6"

NO_EVIDENCE = "Không đủ thông tin trong tài liệu để trả lời câu hỏi này."
