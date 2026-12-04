import pytest
import requests

from app.rag import generation
from app.rag.generation import LLMError, call_llm, call_ollama


class FakeResponse:
    def __init__(self, payload, status: int = 200) -> None:
        self.payload, self.status_code, self.ok = payload, status, status < 400

    def json(self):
        return self.payload


@pytest.mark.parametrize("provider,expected", [("groq", "groq"), ("ollama", "ollama")])
def test_switch_routes_to_selected_provider(monkeypatch: pytest.MonkeyPatch, provider, expected):
    monkeypatch.setattr(generation, "LLM_PROVIDER", provider)
    monkeypatch.setattr(generation, "call_groq", lambda messages, **kw: "groq")
    monkeypatch.setattr(generation, "call_ollama", lambda messages, **kw: "ollama")
    assert call_llm([{"role": "user", "content": "hi"}]) == expected


def test_call_ollama_payload_and_think_stripping(monkeypatch: pytest.MonkeyPatch):
    sent = {}

    def fake_post(url, json=None, timeout=None):
        sent.update(url=url, json=json)
        return FakeResponse({"message": {"content": "<think>nháp</think>\nXin chào!"}})

    monkeypatch.setattr(generation.requests, "post", fake_post)
    assert call_ollama([{"role": "user", "content": "hi"}], temperature=0.3, max_tokens=50) == "Xin chào!"
    assert sent["url"].endswith("/api/chat")
    assert sent["json"]["stream"] is False
    assert sent["json"]["options"] == {"temperature": 0.3, "num_predict": 50, "num_ctx": generation.OLLAMA_NUM_CTX}


@pytest.mark.parametrize(
    "outcome,status",
    [
        (requests.ConnectionError("offline"), 503),
        (requests.Timeout("slow"), 504),
        (FakeResponse({"error": "model not found"}, status=404), 502),
        (FakeResponse({"message": {"content": "  "}}), 502),
    ],
)
def test_call_ollama_errors_become_llm_errors(monkeypatch: pytest.MonkeyPatch, outcome, status):
    def fake_post(url, json=None, timeout=None):
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(generation.requests, "post", fake_post)
    with pytest.raises(LLMError) as error:
        call_ollama([{"role": "user", "content": "hi"}])
    assert error.value.status_code == status
