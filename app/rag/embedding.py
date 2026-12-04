from functools import lru_cache
from threading import Lock

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import EMBEDDING_MODEL

E5_PREFIXES = {
    "intfloat/multilingual-e5-small": ("query: ", "passage: "),
    "intfloat/multilingual-e5-base": ("query: ", "passage: "),
    "intfloat/multilingual-e5-large": ("query: ", "passage: "),
    "intfloat/multilingual-e5-large-instruct": (
        "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ",
        "",
    ),
}

_model_lock = Lock()
_model: SentenceTransformer | None = None
_loaded_model_name: str | None = None


def model_prefixes(model_name: str = EMBEDDING_MODEL) -> tuple[str, str]:
    """Lấy prefix chuẩn của họ E5 cho truy vấn và đoạn văn bản."""
    if model_name in E5_PREFIXES:
        return E5_PREFIXES[model_name]
    if "e5" in model_name.lower():
        return ("query: ", "passage: ")
    return ("", "")


def get_embedding_model() -> SentenceTransformer:
    """Tải singleton model embedding họ E5 theo cơ chế an toàn đa luồng."""
    global _model, _loaded_model_name
    with _model_lock:
        if _model is None or _loaded_model_name != EMBEDDING_MODEL:
            _model = SentenceTransformer(EMBEDDING_MODEL)
            _loaded_model_name = EMBEDDING_MODEL
        return _model


def embed_passages(texts: list[str]) -> np.ndarray:
    """Tạo vector embedding chuẩn hóa L2 (float32) cho danh sách đoạn văn bản."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)
    _, passage_prefix = model_prefixes()
    model = get_embedding_model()
    vectors = model.encode(
        [f"{passage_prefix}{text}" for text in texts],
        normalize_embeddings=True,
        batch_size=16,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


@lru_cache(maxsize=256)
def _embed_query_cached(model_name: str, query: str) -> np.ndarray:
    query_prefix, _ = model_prefixes(model_name)
    model = get_embedding_model()
    vector = model.encode(
        [f"{query_prefix}{query}"],
        normalize_embeddings=True,
        show_progress_bar=False,
    )[0]
    arr = np.asarray(vector, dtype=np.float32)
    arr.flags.writeable = False
    return arr


def embed_query(query: str) -> np.ndarray:
    """Tạo vector embedding chuẩn hóa L2 (float32) cho câu hỏi/truy vấn (có LRU cache)."""
    return _embed_query_cached(EMBEDDING_MODEL, query).copy()


def encode_vector(vector: np.ndarray) -> bytes:
    """Tuần tự hóa một vector float32 sang bytes để lưu SQLite."""
    return np.asarray(vector, dtype=np.float32).tobytes()


def encode_matrix(matrix: np.ndarray) -> bytes:
    """Tuần tự hóa ma trận vector (N, D) float32 sang bytes để lưu SQLite."""
    return np.asarray(matrix, dtype=np.float32).tobytes()


def decode_vector(blob: bytes) -> np.ndarray:
    """Khôi phục một vector float32 từ SQLite BLOB."""
    return np.frombuffer(blob, dtype=np.float32).copy()


def decode_matrix(blob: bytes | None, count: int) -> np.ndarray:
    """Khôi phục ma trận (count, dim) float32 từ SQLite BLOB."""
    if not blob or count <= 0:
        return np.empty((0, 0), dtype=np.float32)
    flat = np.frombuffer(blob, dtype=np.float32)
    if flat.size == 0 or flat.size % count != 0:
        return np.empty((0, 0), dtype=np.float32)
    return flat.reshape(count, flat.size // count).copy()
