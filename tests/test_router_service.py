from pathlib import Path

import pytest
import requests
from fastapi.testclient import TestClient

from app.main import app
from app.services import router_service
from app.services.router_service import RouteDecision, build_state, decide_route

DOCS = ["noi-quy-nhan-su.pdf", "phong-may.md"]
CHAT_PROMPT = "Bạn là trợ lý AI hữu ích"


class FakeResponse:
    def __init__(self, payload, status: int = 200) -> None:
        self.payload, self.status_code = payload, status

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")

    def json(self):
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


@pytest.fixture
def jev(monkeypatch: pytest.MonkeyPatch):
    """Giả lập API Jev; trả về danh sách request đã gửi để kiểm tra body."""
    monkeypatch.setattr(router_service, "TYPESAFE_API_KEY", "test-key")
    sent: list[dict] = []
    state = {"response": FakeResponse({"answers": {"needs_documents": {"type": "noul", "noul": 0.9}}})}

    def fake_post(url, json=None, headers=None, timeout=None):
        sent.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        if isinstance(state["response"], Exception):
            raise state["response"]
        return state["response"]

    monkeypatch.setattr(router_service.requests, "post", fake_post)
    return sent, state


def answer(p: float) -> FakeResponse:
    return FakeResponse({"model": "jev-1.14.0", "answers": {"needs_documents": {"type": "noul", "noul": p}}})


@pytest.mark.parametrize("probability,use_rag", [(0.51, True), (0.49, False), (0.5, True)])
def test_threshold(jev, probability, use_rag):
    _, state = jev
    state["response"] = answer(probability)
    decision = decide_route("Nhân viên được nghỉ phép mấy ngày?", [], DOCS)
    assert decision == RouteDecision(use_rag=use_rag, probability=probability, source="jev")


def test_request_body_follows_systemone_contract(jev):
    sent, _ = jev
    history = [{"role": "user", "content": "x" * 900}, {"role": "assistant", "content": "ok"}]
    decide_route("Thế còn thử việc?", history, DOCS + ["phong-may.md"])

    request = sent[0]
    assert request["url"] == "https://api.typesafe.ai/v1/systemone"
    assert request["headers"]["Authorization"] == "Bearer test-key"
    body = request["json"]
    assert body["model"] == "jev-latest"
    assert body["state"]["question"] == "Thế còn thử việc?"
    assert body["state"]["documents"] == DOCS  # bỏ trùng, giữ thứ tự
    assert len(body["state"]["recent_conversation"][0]["content"]) == router_service.MAX_HISTORY_CHARS
    question = body["questions"]["needs_documents"]
    assert question["type"] == "noul"
    assert set(question["criteria"]) == {"true", "false"}


@pytest.mark.parametrize(
    "response",
    [
        requests.Timeout("timeout"),
        requests.ConnectionError("offline"),
        FakeResponse({"detail": "boom"}, status=500),
        FakeResponse(ValueError("not json")),
        FakeResponse({"answers": {}}),
        FakeResponse({"answers": {"needs_documents": {"noul": 7}}}),
    ],
)
def test_errors_fall_back_to_documents(jev, response):
    _, state = jev
    state["response"] = response
    assert decide_route("Hỏi gì đó", [], DOCS) == RouteDecision(use_rag=True, probability=None, source="fallback")


def test_without_api_key_falls_back_without_calling(jev, monkeypatch: pytest.MonkeyPatch):
    sent, _ = jev
    monkeypatch.setattr(router_service, "TYPESAFE_API_KEY", "")
    assert decide_route("Hỏi gì đó", [], DOCS).source == "fallback"
    assert sent == []


def test_empty_library_goes_to_chat_without_calling(jev):
    sent, _ = jev
    assert decide_route("Nhân viên được nghỉ phép mấy ngày?", [], []) == RouteDecision(False, None, "rule")
    assert sent == []


def test_build_state_keeps_only_recent_messages():
    history = [{"role": "user", "content": str(i)} for i in range(10)]
    state = build_state("q", history, [])
    assert [m["content"] for m in state["recent_conversation"]] == ["6", "7", "8", "9"]


def test_auto_mode_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CHATBOX_DATA_DIR", str(tmp_path))
    prompts: list[str] = []

    def fake_call_groq(messages, *, temperature=0.0, max_tokens=2000):
        prompts.append(messages[0]["content"])
        return "Phòng máy A305 có 36 máy tính dành cho sinh viên."

    monkeypatch.setattr("app.rag.generation.call_groq", fake_call_groq)
    decisions = iter([RouteDecision(True, 0.97, "jev"), RouteDecision(False, 0.03, "jev")])
    seen: list[tuple[str, list[str]]] = []

    def fake_decide(question, history, documents):
        if not documents:
            return decide_route(question, history, documents)  # luật thật: kho trống -> chat thường
        seen.append((question, documents))
        return next(decisions)

    monkeypatch.setattr("app.services.memory_service.decide_route", fake_decide)
    demo_md = Path(__file__).resolve().parents[1] / "demo" / "phong-may.md"

    with TestClient(app) as client:
        conv = client.post("/api/conversations", json={"title": "Auto"}).json()["id"]

        # Kho trống -> chat thường, không cần hỏi Jev.
        empty = client.post(f"/api/conversations/{conv}/turns", data={"question": "Chào bạn"}).json()
        assert empty["route"] == "normal"
        assert seen == []

        client.post("/api/memory/upload", files=[("files", ("phong-may.md", demo_md.read_bytes(), "text/markdown"))])

        rag = client.post(
            f"/api/conversations/{conv}/turns", data={"question": "Phòng máy A305 có bao nhiêu máy tính?"}
        ).json()
        assert rag["route"] == "grounded"
        assert not prompts[-1].startswith(CHAT_PROMPT)  # đi nhánh RAG
        assert seen[0][1] == ["phong-may.md"]

        chat = client.post(f"/api/conversations/{conv}/turns", data={"question": "Cảm ơn nhé", "mode": "auto"}).json()
        assert chat["route"] == "normal"
        assert prompts[-1].startswith(CHAT_PROMPT)  # đi nhánh chat thường

        # Chọn tay vẫn ép được chế độ, không hỏi Jev.
        forced = client.post(
            f"/api/conversations/{conv}/turns", data={"question": "Cảm ơn nhé", "mode": "grounded"}
        ).json()
        assert forced["route"] == "grounded"
        assert len(seen) == 2
