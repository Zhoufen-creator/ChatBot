import re
import time

import requests

from app.config import (
    GROQ_API_KEY,
    GROQ_API_URL,
    GROQ_MODEL,
    GROQ_TIMEOUT_SECONDS,
    NO_EVIDENCE,
    OLLAMA_CHAT_MODEL,
    OLLAMA_NUM_CTX,
    OLLAMA_TIMEOUT_SECONDS,
    OLLAMA_URL,
)
from app.models.chat import DocumentChatResponse, DocumentSource
from app.rag.chunking import with_context
from app.rag.text_utils import normalized_words

# ===== CÔNG TẮC LLM sinh câu trả lời =====
# "ollama": Qwen3 chạy local qua Ollama (miễn phí) | "groq": Groq API.
LLM_PROVIDER = "ollama"
LLM_MODEL = OLLAMA_CHAT_MODEL if LLM_PROVIDER == "ollama" else GROQ_MODEL

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
CITATION_RE = re.compile(r"\s*\[(\d+(?:\s*,\s*\d+)*)\]")


class LLMError(Exception):
    """Lỗi khi giao tiếp với dịch vụ mô hình ngôn ngữ."""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


def build_grounded_prompt(question: str, sources: list[DocumentSource]) -> str:
    """Tạo prompt trả lời tự nhiên dựa trên tài liệu, không lặp lại câu hỏi hay chèn trích dẫn."""
    blocks = []
    for source in sources:
        body = with_context(source.context, source.excerpt)
        blocks.append(body)

    context = "\n\n---\n\n".join(blocks)
    return (
        "Bạn là trợ lý AI thân thiện và chính xác.\n"
        "Chỉ sử dụng thông tin có trong phần TÀI LIỆU bên dưới, tuyệt đối không bịa thêm hoặc dùng kiến thức ngoài.\n"
        "Trả lời trực tiếp, tự nhiên, rõ ràng bằng ngôn ngữ của câu hỏi.\n"
        "KHÔNG lặp lại câu hỏi, KHÔNG ghi số trích dẫn kiểu [1], [2] hay nhắc tên tệp/đoạn nguồn.\n"
        "Nếu giả định trong câu hỏi mâu thuẫn với tài liệu, hãy giải thích ngắn gọn theo đúng nội dung tài liệu.\n"
        f'Nếu tài liệu không có thông tin để trả lời, chỉ trả lời đúng câu: "{NO_EVIDENCE}"\n\n'
        f"TÀI LIỆU:\n{context}\n\n"
        f"CÂU HỎI: {question}\n\n"
        "TRẢ LỜI:"
    )


def strip_citations(answer: str, total_sources: int) -> str:
    """Loại bỏ ký hiệu [1], [2] nếu mô hình vô tình chèn vào câu trả lời."""
    def replace(match: re.Match[str]) -> str:
        numbers = [int(token.strip()) for token in match.group(1).split(",")]
        if all(1 <= num <= max(1, total_sources) for num in numbers):
            return ""
        return match.group(0)

    cleaned = CITATION_RE.sub(replace, answer)
    return re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned).strip()


def is_no_evidence_answer(answer: str) -> bool:
    """Kiểm tra phản hồi báo thiếu thông tin."""
    folded = " ".join(normalized_words(answer))
    return (
        "khong du thong tin trong tai lieu" in folded
        or "toi khong tim thay thong tin nay trong tai lieu" in folded
        or "khong co thong tin trong tai lieu" in folded
    )


def call_groq(
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.0,
    max_tokens: int = 2000,
) -> str:
    """Gọi Groq Chat Completions API với cơ chế retry 429 và xử lý lỗi chuẩn."""
    if not GROQ_API_KEY:
        raise LLMError("Chưa cấu hình khóa API trong tệp .env.", 503)

    payload = {
        "model": GROQ_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if "gpt-oss" in GROQ_MODEL:
        payload["reasoning_effort"] = "low"

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }

    for attempt in range(4):
        try:
            response = requests.post(
                GROQ_API_URL,
                headers=headers,
                json=payload,
                timeout=GROQ_TIMEOUT_SECONDS,
            )
        except requests.Timeout as error:
            raise LLMError("Máy chủ AI phản hồi quá lâu. Hãy thử gửi lại.", 504) from error
        except requests.RequestException as error:
            raise LLMError("Không kết nối được tới máy chủ AI. Hãy kiểm tra kết nối mạng.", 503) from error

        if response.status_code == 429:
            if attempt < 3:
                time.sleep(2 * (attempt + 1))
                continue
            raise LLMError("Hệ thống đang bận. Hãy thử lại sau ít giây.", 429)

        if response.status_code == 401:
            raise LLMError("Khóa API không hợp lệ hoặc đã hết hạn.", 502)

        if not response.ok:
            raise LLMError(f"Hệ thống gặp lỗi ({response.status_code}) khi tạo câu trả lời.", 502)

        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise LLMError("Phản hồi từ hệ thống có định dạng không hợp lệ.", 502) from error

        if not isinstance(content, str) or not content.strip():
            raise LLMError("Hệ thống không trả về nội dung câu trả lời.", 502)
        return content.strip()

    raise LLMError("Hệ thống đang quá tải. Hãy thử lại sau.", 503)


def call_ollama(
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.0,
    max_tokens: int = 2000,
) -> str:
    """Gọi Qwen3 chạy local qua Ollama (/api/chat), cùng chữ ký và kiểu lỗi với call_groq."""
    payload = {
        "model": OLLAMA_CHAT_MODEL,
        "messages": messages,
        "stream": False,
        "keep_alive": "30m",
        "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": OLLAMA_NUM_CTX},
    }
    try:
        response = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=OLLAMA_TIMEOUT_SECONDS)
    except requests.Timeout as error:
        raise LLMError("Mô hình local phản hồi quá lâu. Hãy thử lại.", 504) from error
    except requests.RequestException as error:
        raise LLMError("Không kết nối được Ollama. Hãy mở Ollama trên máy rồi thử lại.", 503) from error

    if response.status_code == 404:
        raise LLMError(f"Ollama chưa có model {OLLAMA_CHAT_MODEL}. Hãy chạy: ollama pull {OLLAMA_CHAT_MODEL}", 502)
    if not response.ok:
        raise LLMError(f"Mô hình local gặp lỗi ({response.status_code}) khi tạo câu trả lời.", 502)

    try:
        content = response.json()["message"]["content"]
    except (KeyError, TypeError, ValueError) as error:
        raise LLMError("Phản hồi từ mô hình local có định dạng không hợp lệ.", 502) from error

    content = THINK_RE.sub("", content or "").strip()
    if not content:
        raise LLMError("Mô hình local không trả về nội dung câu trả lời.", 502)
    return content


def call_llm(
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.0,
    max_tokens: int = 2000,
) -> str:
    """Gọi LLM theo công tắc LLM_PROVIDER ở đầu file ("groq" hoặc "ollama")."""
    if LLM_PROVIDER == "ollama":
        return call_ollama(messages, temperature=temperature, max_tokens=max_tokens)
    return call_groq(messages, temperature=temperature, max_tokens=max_tokens)


def generate_chat_reply(question: str, history: list[dict[str, str]] | None = None) -> str:
    """Sinh câu trả lời chế độ Chat thường."""
    messages: list[dict[str, str]] = [
        {"role": "system", "content": "Bạn là trợ lý AI hữu ích, trả lời tự nhiên, ngắn gọn và rõ ràng bằng ngôn ngữ của người dùng."}
    ]
    if history:
        messages.extend(history[-8:])
    messages.append({"role": "user", "content": question})
    return call_llm(messages, temperature=0.3)


def generate_grounded_answer(question: str, candidates: list[DocumentSource]) -> DocumentChatResponse:
    """Sinh câu trả lời trực tiếp dựa trên nội dung tài liệu đã chọn."""
    if not candidates:
        return DocumentChatResponse(answer=NO_EVIDENCE)

    prompt = build_grounded_prompt(question, candidates)
    raw_answer = call_llm([{"role": "user", "content": prompt}], temperature=0.0)
    answer = strip_citations(raw_answer, len(candidates))

    if is_no_evidence_answer(answer):
        return DocumentChatResponse(answer=NO_EVIDENCE, sources=[])

    return DocumentChatResponse(answer=answer, sources=[])
