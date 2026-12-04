import base64
import json
import logging
import math
import re
from hashlib import sha256
from threading import Lock

import numpy as np
import redis
import requests
from redis.exceptions import RedisError

from app.config import (
    CACHE_TTL_SECONDS,
    CHUNK_MAX_CHARS,
    CHUNK_OVERLAP_CHARS,
    EMBEDDING_MODEL,
    OLLAMA_URL,
    REDIS_URL,
    RETRIEVAL_VERSION,
    SEMANTIC_CANDIDATE_THRESHOLD,
    SEMANTIC_CANDIDATE_TOP_K,
    SEMANTIC_JUDGE_MODEL,
    SEMANTIC_JUDGE_NUM_CTX,
    SEMANTIC_JUDGE_THRESHOLD,
    SEMANTIC_JUDGE_TIMEOUT_SECONDS,
    TOP_K_MULTI,
    TOP_K_SINGLE,
)
from app.models.chat import DocumentChatResponse
from app.rag.generation import LLM_MODEL
from app.rag.embedding import decode_vector, embed_query, encode_vector
from app.rag.text_utils import normalized_words

MAX_SEMANTIC_ENTRIES = 100
PERCENT_RE = re.compile(r"\d+(?:[.,]\d+)?\s*%")

JUDGE_SYSTEM_PROMPT = (
    "Bạn là bộ kiểm tra Semantic Cache. Hai câu hỏi TƯƠNG ĐƯƠNG khi một câu trả lời đúng và đầy đủ cho câu này "
    "cũng đúng và đầy đủ cho câu kia.\n"
    "- Khác cách diễn đạt, văn nói, từ lóng, viết tắt, viết không dấu, xen tiếng Anh, thứ tự ý: vẫn TƯƠNG ĐƯƠNG.\n"
    "- KHÔNG tương đương nếu khác bất kỳ chi tiết nào làm thay đổi câu trả lời: đối tượng/nhóm người, thuộc tính "
    "được hỏi, hành động, điều kiện, con số, mốc thời gian, phạm vi; hoặc một câu hỏi thêm/bớt ý so với câu kia.\n"
    "Chỉ trả lời đúng một từ: YES nếu tương đương, NO nếu không."
)

logger = logging.getLogger(__name__)
_client_lock = Lock()
_client: redis.Redis | None = None
_client_url: str | None = None


def get_redis() -> redis.Redis | None:
    """Trả về Redis client dùng chung, hoặc None nếu chưa cấu hình REDIS_URL."""
    global _client, _client_url
    if not REDIS_URL:
        return None
    with _client_lock:
        if _client is None or _client_url != REDIS_URL:
            _client = redis.from_url(
                REDIS_URL,
                decode_responses=True,
                socket_connect_timeout=2,
                socket_timeout=2,
            )
            _client_url = REDIS_URL
        return _client


def normalize_question(question: str) -> str:
    """Chuẩn hóa chữ thường, khoảng trắng và dấu câu cuối để tăng tỷ lệ hit Exact Cache."""
    collapsed = " ".join(question.strip().casefold().split())
    return collapsed.rstrip("?.!… ")


def _scope_metadata(signature: str, revision: int) -> dict:
    return {
        "content": signature,
        "revision": revision,
        "model": LLM_MODEL,
        "embedding_model": EMBEDDING_MODEL,
        "retrieval": RETRIEVAL_VERSION,
        "chunk_max_chars": CHUNK_MAX_CHARS,
        "chunk_overlap_chars": CHUNK_OVERLAP_CHARS,
        "top_k_single": TOP_K_SINGLE,
        "top_k_multi": TOP_K_MULTI,
    }


def build_cache_key(question: str, signature: str, revision: int) -> str:
    """Tạo khóa Exact Cache trong Redis gắn với revision của kho tài liệu và cấu hình RAG."""
    payload = {**_scope_metadata(signature, revision), "question": normalize_question(question)}
    digest = sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    return f"chatbox:ans:v{revision}:{digest}"


def build_scope_key(signature: str, revision: int) -> str:
    """Tạo khóa nhóm Semantic Cache trong Redis cho cùng tập tài liệu và revision."""
    digest = sha256(
        json.dumps(_scope_metadata(signature, revision), sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return f"chatbox:sem:v2:r{revision}:{digest}"


def _identifier_tokens(text: str) -> list[str]:
    """Trích các mã định danh/con số (vd: A305, B202, 20) của câu hỏi.

    Bỏ qua tỷ lệ phần trăm (vd: "từ xa 100%") vì đó là cách diễn đạt, không phải đối tượng được hỏi.
    """
    stripped = PERCENT_RE.sub(" ", text)
    return sorted({token for token in normalized_words(stripped) if any(ch.isdigit() for ch in token)})


def identifiers_conflict(a: list[str], b: list[str]) -> bool:
    """Bộ lọc rẻ trước khi gọi LLM: chỉ loại khi CẢ HAI câu nêu mã số và không bên nào bao hàm bên kia.

    - A305 vs B202 -> xung đột (khác đối tượng).
    - ["6"] vs ["6", "2024"] -> không xung đột (một câu nêu thêm chi tiết).
    - ["6"] vs [] ("6 tháng" vs "nửa năm") -> không xung đột, để LLM quyết định.
    """
    set_a, set_b = set(a), set(b)
    if not set_a or not set_b:
        return False
    return not (set_a <= set_b or set_b <= set_a)


def judge_probability(question_a: str, question_b: str, model: str | None = None) -> float | None:
    """Xác suất (0..1) để hai câu hỏi tương đương, do LLM local (Ollama) chấm.

    Chỉ sinh đúng 1 token rồi đọc logprob của YES/NO nên nhanh và cho điểm liên tục để đặt ngưỡng.
    Trả về None khi Ollama không khả dụng (semantic cache khi đó coi như miss, luồng chính không bị ảnh hưởng).
    """
    payload = {
        "model": model or SEMANTIC_JUDGE_MODEL,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": f"Câu hỏi A: {question_a}\nCâu hỏi B: {question_b}\nTương đương?"},
        ],
        "stream": False,
        "logprobs": True,
        "top_logprobs": 10,
        "keep_alive": "30m",
        "options": {"temperature": 0, "num_predict": 1, "num_ctx": SEMANTIC_JUDGE_NUM_CTX},
    }
    try:
        response = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=SEMANTIC_JUDGE_TIMEOUT_SECONDS)
        response.raise_for_status()
        top = response.json()["logprobs"][0]["top_logprobs"]
    except (requests.RequestException, KeyError, IndexError, TypeError, ValueError) as error:
        logger.warning("Không gọi được LLM local để xác nhận Semantic Cache: %s", error)
        return None

    yes = no = 0.0
    for item in top:
        token = item["token"].strip().upper()
        if token in {"YES", "Y"}:
            yes += math.exp(item["logprob"])
        elif token in {"NO", "N"}:
            no += math.exp(item["logprob"])
    return yes / (yes + no) if yes + no > 0 else 0.0


def get_cached_reply(cache_key: str | None) -> DocumentChatResponse | None:
    """Đọc câu trả lời khớp chính xác từ Redis; trả về None nếu miss hoặc Redis gặp sự cố."""
    if not cache_key:
        return None
    client = get_redis()
    if client is None:
        return None
    try:
        raw = client.get(cache_key)
        return DocumentChatResponse.model_validate_json(raw) if raw else None
    except (RedisError, ValueError) as error:
        logger.warning("Không đọc được Redis cache: %s", error)
        return None


def set_cached_reply(cache_key: str | None, reply: DocumentChatResponse) -> None:
    """Lưu câu trả lời khớp chính xác vào Redis kèm TTL."""
    if not cache_key or CACHE_TTL_SECONDS <= 0 or not reply.answer.strip():
        return
    client = get_redis()
    if client is None:
        return
    try:
        client.setex(cache_key, CACHE_TTL_SECONDS, reply.model_dump_json())
    except RedisError as error:
        logger.warning("Không ghi được Redis cache: %s", error)


def get_semantic_cached_reply(question: str, scope_key: str | None) -> DocumentChatResponse | None:
    """Tìm câu hỏi đồng nghĩa trong Redis Semantic Cache theo 2 tầng.

    1. E5 (đã nạp sẵn cho RAG) lấy tối đa SEMANTIC_CANDIDATE_TOP_K câu đã lưu có cosine >= ngưỡng ứng viên.
       Tầng này chỉ cần KHÔNG BỎ SÓT; E5 không phân biệt được câu khác nhau một từ (mở/đóng cửa, dưới/trên 1 năm).
    2. LLM local xác nhận từng ứng viên (điểm cao trước); hit khi P(YES) >= SEMANTIC_JUDGE_THRESHOLD.
    """
    if not scope_key or SEMANTIC_CANDIDATE_TOP_K <= 0:
        return None
    client = get_redis()
    if client is None:
        return None
    try:
        raw_entries = client.lrange(scope_key, 0, MAX_SEMANTIC_ENTRIES - 1)
    except RedisError as error:
        logger.warning("Không đọc được Redis semantic cache: %s", error)
        return None
    if not raw_entries:
        return None

    q_ids = _identifier_tokens(question)
    entries: list[dict] = []
    vectors: list[np.ndarray] = []
    for raw in raw_entries:
        try:
            entry = json.loads(raw)
            if identifiers_conflict(entry.get("identifiers", []), q_ids):
                continue
            vec = decode_vector(base64.b64decode(entry["vector_b64"]))
            if vec.size == 0:
                continue
            entries.append(entry)
            vectors.append(vec)
        except (ValueError, KeyError, TypeError):
            continue
    if not entries:
        return None

    q_vec = embed_query(question)
    matrix = np.vstack(vectors)
    if matrix.shape[1] != q_vec.shape[0]:
        return None
    scores = matrix @ q_vec
    ranked = [int(i) for i in np.argsort(-scores) if scores[i] >= SEMANTIC_CANDIDATE_THRESHOLD]

    for idx in ranked[:SEMANTIC_CANDIDATE_TOP_K]:
        probability = judge_probability(question, entries[idx]["question"])
        if probability is None:
            return None  # LLM local không khả dụng -> bỏ qua semantic cache.
        if probability >= SEMANTIC_JUDGE_THRESHOLD:
            try:
                return DocumentChatResponse.model_validate(entries[idx]["reply"])
            except (ValueError, KeyError) as error:
                logger.warning("Dữ liệu Redis semantic cache không hợp lệ: %s", error)
                return None
    return None


def set_semantic_cached_reply(scope_key: str | None, question: str, reply: DocumentChatResponse) -> None:
    """Lưu câu hỏi gốc, vector E5 và mã số vào Redis Semantic Cache."""
    if not scope_key or CACHE_TTL_SECONDS <= 0 or SEMANTIC_CANDIDATE_TOP_K <= 0 or not reply.answer.strip():
        return
    client = get_redis()
    if client is None:
        return
    try:
        entry = {
            "question": question.strip(),
            "identifiers": _identifier_tokens(question),
            "vector_b64": base64.b64encode(encode_vector(embed_query(question))).decode("ascii"),
            "reply": reply.model_dump(),
        }
        pipe = client.pipeline()
        pipe.lpush(scope_key, json.dumps(entry, ensure_ascii=False))
        pipe.ltrim(scope_key, 0, MAX_SEMANTIC_ENTRIES - 1)
        pipe.expire(scope_key, CACHE_TTL_SECONDS)
        pipe.execute()
    except RedisError as error:
        logger.warning("Không ghi được Redis semantic cache: %s", error)
