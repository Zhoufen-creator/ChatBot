import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_DIR / ".env")

# Bí mật / biến hạ tầng theo môi trường chạy
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
TYPESAFE_API_KEY = os.getenv("TYPESAFE_API_KEY", "")
REDIS_URL = os.getenv("REDIS_URL", "")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")

# Cấu hình mô hình & xử lý tài liệu
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "openai/gpt-oss-20b"
GROQ_TIMEOUT_SECONDS = 120

OLLAMA_CHAT_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
OLLAMA_TIMEOUT_SECONDS = 300
# Dùng chung cho sinh câu trả lời và bộ xác nhận Semantic Cache: khác num_ctx thì Ollama phải nạp lại model.
OLLAMA_NUM_CTX = 8192

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
CHUNK_MAX_CHARS = 800
CHUNK_OVERLAP_CHARS = 100

TOP_K_SINGLE = 5
TOP_K_MULTI = 8
MAX_FILES = 4
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_TEXT_CHARS = 250_000
MAX_PDF_PAGES = 60

CACHE_TTL_SECONDS = 86400
# Semantic Cache 2 tầng (đo trên tests/data/semantic_cache_pairs.json bằng scripts/eval_semantic_cache.py):
# 1) E5 lấy ứng viên: cặp cùng nghĩa thấp nhất ~0.77, nên ngưỡng thấp để không bỏ sót.
# 2) LLM local qua Ollama xác nhận: precision 100%, recall ~93%; model rất dứt khoát nên ngưỡng 0.5–0.99 cho cùng kết quả.
SEMANTIC_CANDIDATE_THRESHOLD = 0.75
SEMANTIC_CANDIDATE_TOP_K = 3  # 0 = tắt Semantic Cache
SEMANTIC_JUDGE_MODEL = OLLAMA_CHAT_MODEL
SEMANTIC_JUDGE_THRESHOLD = 0.9
SEMANTIC_JUDGE_TIMEOUT_SECONDS = 30
SEMANTIC_JUDGE_NUM_CTX = OLLAMA_NUM_CTX

# Router chế độ "Tự động": Jev (TypeSafe) quyết định câu hỏi có cần tra tài liệu (RAG) hay chat thường.
TYPESAFE_API_URL = "https://api.typesafe.ai/v1/systemone"
ROUTER_MODEL = "jev-latest"
ROUTER_RAG_THRESHOLD = 0.5
ROUTER_TIMEOUT_SECONDS = 5
ROUTER_HISTORY_MESSAGES = 4
ROUTER_MAX_DOCUMENTS = 30

RETRIEVAL_VERSION = "e5-recursive-2"
EXTRACTION_VERSION = "markitdown-1"
PDF_EXTRACTION_VERSION = "markitdown-pdf-1"

NO_EVIDENCE = "Không đủ thông tin trong tài liệu để trả lời câu hỏi này."
