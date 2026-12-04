"""Router cho chế độ "Tự động": nhờ model quyết định Jev (TypeSafe) chọn tra tài liệu (RAG) hay chat thường."""

import logging
from dataclasses import dataclass
from typing import Literal

import requests

from app.config import (
    ROUTER_HISTORY_MESSAGES,
    ROUTER_MAX_DOCUMENTS,
    ROUTER_MODEL,
    ROUTER_RAG_THRESHOLD,
    ROUTER_TIMEOUT_SECONDS,
    TYPESAFE_API_KEY,
    TYPESAFE_API_URL,
)

logger = logging.getLogger(__name__)

MAX_HISTORY_CHARS = 500
QUESTION_NAME = "needs_documents"

ROUTER_QUESTION = {
    "type": "noul",
    "instructions": (
        "Người dùng đang trò chuyện với một trợ lý có kho tài liệu nội bộ (danh sách tên ở 'documents'). "
        "Để trả lời đúng câu hỏi mới nhất ('question'), trợ lý có cần tra cứu nội dung các tài liệu đó không?"
    ),
    "criteria": {
        "true": (
            "Câu hỏi cần thông tin cụ thể có thể nằm trong tài liệu: quy định, chính sách, thủ tục, số liệu, "
            "lịch, địa điểm, con người của tổ chức; hoặc yêu cầu tóm tắt, trích dẫn, so sánh tài liệu; "
            "hoặc câu hỏi nối tiếp một chủ đề đang tra cứu trong 'recent_conversation'."
        ),
        "false": (
            "Chào hỏi, cảm ơn, tán gẫu, kiến thức phổ thông, viết/dịch/sửa văn bản do người dùng tự cung cấp, "
            "lập trình, toán, hoặc bất kỳ yêu cầu nào không phụ thuộc nội dung tài liệu nội bộ."
        ),
    },
}


@dataclass(frozen=True)
class RouteDecision:
    use_rag: bool
    probability: float | None
    source: Literal["jev", "rule", "fallback"]


def build_state(question: str, history: list[dict[str, str]], documents: list[str]) -> dict:
    """Ngữ cảnh gửi Jev: câu hỏi, vài lượt chat gần nhất (cắt ngắn) và tên tài liệu đã lưu."""
    recent = [
        {"role": item["role"], "content": item["content"][:MAX_HISTORY_CHARS]}
        for item in history[-ROUTER_HISTORY_MESSAGES:]
        if item.get("content")
    ]
    return {
        "question": question,
        "recent_conversation": recent,
        "documents": list(dict.fromkeys(documents))[:ROUTER_MAX_DOCUMENTS],
    }


def ask_jev(state: dict) -> float | None:
    """Trả về xác suất "cần tra tài liệu" (0..1) từ Jev, hoặc None nếu lỗi/không cấu hình."""
    if not TYPESAFE_API_KEY:
        return None
    payload = {"model": ROUTER_MODEL, "state": state, "questions": {QUESTION_NAME: ROUTER_QUESTION}}
    headers = {"Authorization": f"Bearer {TYPESAFE_API_KEY}", "Content-Type": "application/json"}
    try:
        response = requests.post(TYPESAFE_API_URL, json=payload, headers=headers, timeout=ROUTER_TIMEOUT_SECONDS)
        response.raise_for_status()
        probability = float(response.json()["answers"][QUESTION_NAME]["noul"])
    except (requests.RequestException, KeyError, TypeError, ValueError) as error:
        logger.warning("Không gọi được Jev để chọn chế độ trả lời: %s", error)
        return None
    if not 0.0 <= probability <= 1.0:
        logger.warning("Jev trả về xác suất ngoài khoảng [0, 1]: %s", probability)
        return None
    return probability


def decide_route(question: str, history: list[dict[str, str]], documents: list[str]) -> RouteDecision:
    """Quyết định trả lời bằng RAG hay chat thường. Không bao giờ raise: lỗi thì dùng hành vi mặc định."""
    if not documents:
        return RouteDecision(use_rag=False, probability=None, source="rule")
    probability = ask_jev(build_state(question, history, documents))
    if probability is None:
        # Mặc định cũ của ứng dụng là "Theo tài liệu"; người dùng vẫn có thể chọn "Chat thường".
        return RouteDecision(use_rag=True, probability=None, source="fallback")
    return RouteDecision(use_rag=probability >= ROUTER_RAG_THRESHOLD, probability=probability, source="jev")
