import pytest


@pytest.fixture(autouse=True)
def _isolate_redis_cache(monkeypatch: pytest.MonkeyPatch):
    """Cô lập unit/integration test khỏi Redis thật trên host trừ khi test tự bật mock."""
    monkeypatch.setattr("app.services.cache_service.REDIS_URL", "")
    monkeypatch.setattr("app.services.cache_service._client", None)
    monkeypatch.setattr("app.services.cache_service._client_url", None)


@pytest.fixture(autouse=True)
def _isolate_typesafe(monkeypatch: pytest.MonkeyPatch):
    """Không bao giờ gọi Jev thật khi chạy test (tốn phí); test router tự giả lập khi cần."""
    monkeypatch.setattr("app.services.router_service.TYPESAFE_API_KEY", "")


@pytest.fixture(autouse=True)
def _force_mocked_llm_provider(monkeypatch: pytest.MonkeyPatch):
    """Test giả lập call_groq; ép công tắc về "groq" để không gọi Ollama/Groq thật dù generation.py đang chọn gì."""
    monkeypatch.setattr("app.rag.generation.LLM_PROVIDER", "groq")

    def groq_forbidden(*_args, **_kwargs):
        raise RuntimeError("Không được gọi Groq thật trong test; hãy giả lập call_groq.")

    # Test nào cần LLM sẽ tự monkeypatch call_groq đè lên hàm chặn này.
    monkeypatch.setattr("app.rag.generation.call_groq", groq_forbidden)
