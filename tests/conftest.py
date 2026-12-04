import pytest


@pytest.fixture(autouse=True)
def _isolate_redis_cache(monkeypatch: pytest.MonkeyPatch):
    """Cô lập unit/integration test khỏi Redis thật trên host trừ khi test tự bật mock."""
    monkeypatch.setattr("app.services.cache_service.REDIS_URL", "")
    monkeypatch.setattr("app.services.cache_service._client", None)
    monkeypatch.setattr("app.services.cache_service._client_url", None)
