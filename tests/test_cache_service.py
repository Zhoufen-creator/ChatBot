from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from redis.exceptions import RedisError

from app.main import app
from app.models.chat import DocumentChatResponse
from app.services.cache_service import (
    build_cache_key,
    get_cached_reply,
    normalize_question,
    set_cached_reply,
)


class FakePipeline:
    def __init__(self, store: "FakeRedis") -> None:
        self.store = store
        self.ops: list[tuple] = []

    def lpush(self, key: str, value: str):
        self.ops.append(("lpush", key, value))
        return self

    def ltrim(self, key: str, start: int, stop: int):
        self.ops.append(("ltrim", key, start, stop))
        return self

    def expire(self, key: str, ttl: int):
        self.ops.append(("expire", key, ttl))
        return self

    def execute(self):
        for op, *args in self.ops:
            if op == "lpush":
                key, value = args
                self.store.lists.setdefault(key, []).insert(0, value)
            elif op == "ltrim":
                key, start, stop = args
                items = self.store.lists.get(key, [])
                self.store.lists[key] = items[start : stop + 1]
            elif op == "expire":
                pass
        self.ops.clear()


class FakeRedis:
    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.lists: dict[str, list[str]] = {}

    def get(self, key: str) -> str | None:
        return self.kv.get(key)

    def setex(self, key: str, _ttl: int, value: str) -> None:
        self.kv[key] = value

    def lrange(self, key: str, start: int, stop: int) -> list[str]:
        return self.lists.get(key, [])[start : stop + 1]

    def pipeline(self) -> FakePipeline:
        return FakePipeline(self)


def test_normalize_question_and_cache_key():
    k1 = build_cache_key("Phòng máy A305 ở đâu?", "[]", 1)
    k2 = build_cache_key("  phòng   máy a305 ở đâu ! ", "[]", 1)
    k3 = build_cache_key("Phòng máy A305 ở đâu?", "[]", 2)
    assert normalize_question("  Phòng  A305? ") == "phòng a305"
    assert k1 == k2
    assert k1 != k3


def test_redis_exact_and_semantic_cache_across_conversations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CHATBOX_DATA_DIR", str(tmp_path))
    fake_redis = FakeRedis()
    monkeypatch.setattr("app.services.cache_service.get_redis", lambda: fake_redis)

    calls = 0

    def fake_call_groq(messages, *, temperature=0.0, max_tokens=2000):
        nonlocal calls
        calls += 1
        prompt = messages[-1]["content"]
        q_part = prompt.split("CÂU HỎI:")[-1]
        if "B202" in q_part:
            return "Không đủ thông tin trong tài liệu để trả lời câu hỏi này."
        if "mở cửa" in q_part:
            return "Phòng máy mở cửa 07:30–17:00 từ thứ Hai đến thứ Sáu."
        if "nằm ở đâu" in q_part or "ở đâu" in q_part:
            return "Phòng máy A305 nằm ở tầng 3, tòa nhà A."
        if "bao lâu" in q_part:
            return "Sinh viên cần đăng ký ca tự học trước ít nhất 24 giờ."
        return "Phòng máy A305 có 36 máy tính dành cho sinh viên."

    monkeypatch.setattr("app.rag.generation.call_groq", fake_call_groq)

    # LLM xác nhận (Ollama) được giả lập: chỉ các câu cùng nhóm ý nghĩa mới tương đương.
    same_meaning_groups = [
        {"phòng máy a305 có bao nhiêu máy tính", "tổng số máy tính ở phòng a305 là mấy máy"},
        {"phòng máy a305 nằm ở đâu", "cho mình hỏi phòng a305 ở chỗ nào vậy"},
    ]
    judged: list[tuple[str, str]] = []

    def fake_judge(a: str, b: str, model=None) -> float:
        judged.append((a, b))
        na, nb = normalize_question(a), normalize_question(b)
        return 1.0 if any(na in g and nb in g for g in same_meaning_groups) else 0.0

    monkeypatch.setattr("app.services.cache_service.judge_probability", fake_judge)
    demo_md = Path(__file__).resolve().parents[1] / "demo" / "phong-may.md"

    with TestClient(app) as client:
        client.post(
            "/api/memory/upload",
            files=[("files", ("phong-may.md", demo_md.read_bytes(), "text/markdown"))],
        )
        c1 = client.post("/api/conversations", json={"title": "Hội thoại 1"}).json()["id"]
        c2 = client.post("/api/conversations", json={"title": "Hội thoại 2"}).json()["id"]

        # 1. Hỏi lần đầu ở c1 -> gọi Groq (miss cache).
        r1 = client.post(
            f"/api/conversations/{c1}/turns",
            data={"question": "Phòng máy A305 có bao nhiêu máy tính?", "mode": "grounded"},
        ).json()
        assert r1["cached"] is False
        assert "36 máy tính" in r1["answer"]
        assert calls == 1

        # 2. Hỏi lại y hệt (khác hoa/thường & dấu câu) ở c2 -> hit Exact Redis Cache.
        r2 = client.post(
            f"/api/conversations/{c2}/turns",
            data={"question": "phòng máy a305 có bao nhiêu máy tính", "mode": "grounded"},
        ).json()
        assert r2["cached"] is True
        assert r2["answer"] == r1["answer"]
        assert calls == 1

        # 3. Hỏi câu đồng nghĩa khác cách diễn đạt ở c2 -> hit Semantic Redis Cache.
        r3 = client.post(
            f"/api/conversations/{c2}/turns",
            data={"question": "Tổng số máy tính ở phòng A305 là mấy máy?", "mode": "grounded"},
        ).json()
        assert r3["cached"] is True
        assert r3["answer"] == r1["answer"]
        assert calls == 1

        # 4. Đổi cách hỏi vị trí kèm từ đệm giao tiếp -> vẫn hit Semantic Cache sau khi hỏi lần đầu.
        loc1 = client.post(
            f"/api/conversations/{c1}/turns",
            data={"question": "Phòng máy A305 nằm ở đâu?", "mode": "grounded"},
        ).json()
        assert loc1["cached"] is False
        assert calls == 2

        loc2 = client.post(
            f"/api/conversations/{c2}/turns",
            data={"question": "Cho mình hỏi phòng A305 ở chỗ nào vậy?", "mode": "grounded"},
        ).json()
        assert loc2["cached"] is True
        assert loc2["answer"] == loc1["answer"]
        assert calls == 2

        # 5. Cùng đối tượng A305 nhưng hỏi thuộc tính khác (giờ mở cửa) -> KHÔNG hit nhầm vị trí.
        time_resp = client.post(
            f"/api/conversations/{c2}/turns",
            data={"question": "Phòng máy A305 mở cửa lúc mấy giờ?", "mode": "grounded"},
        ).json()
        assert time_resp["cached"] is False
        assert calls == 3
        assert judged, "Semantic Cache phải hỏi LLM xác nhận trước khi trả lời từ cache"

        # 6. Hỏi đối tượng khác (B202 thay vì A305) -> KHÔNG được hit nhầm Semantic Cache.
        r4 = client.post(
            f"/api/conversations/{c2}/turns",
            data={"question": "Phòng máy B202 có bao nhiêu máy tính?", "mode": "grounded"},
        ).json()
        assert r4["cached"] is False
        assert calls == 4

        # 7. Khi nạp thêm tài liệu mới -> revision tăng, cache cũ bị bỏ qua an toàn.
        client.post(
            f"/api/conversations/{c1}/turns",
            data={"question": "Ghi nhớ rằng: Phòng máy A305 vừa bổ sung thêm máy mới.", "mode": "grounded"},
        )
        r5 = client.post(
            f"/api/conversations/{c2}/turns",
            data={"question": "Phòng máy A305 có bao nhiêu máy tính?", "mode": "grounded"},
        ).json()
        assert r5["cached"] is False
        assert calls == 5


def test_redis_error_degrades_gracefully(monkeypatch: pytest.MonkeyPatch):
    class BrokenRedis:
        def get(self, _key: str):
            raise RedisError("connection refused")

        def setex(self, _key: str, _ttl: int, _value: str):
            raise RedisError("connection refused")

    monkeypatch.setattr("app.services.cache_service.get_redis", lambda: BrokenRedis())
    assert get_cached_reply("chatbox:ans:v1:abc") is None
    set_cached_reply("chatbox:ans:v1:abc", DocumentChatResponse(answer="ok"))


REMOTE_PARAPHRASES = [
    "Kỹ sư phần mềm có thâm niên 6 tháng tại công ty có đủ điều kiện làm việc từ xa toàn thời gian không? "
    "Trường hợp không áp dụng, nhân sự bắt buộc có mặt tại văn phòng vào thứ mấy?",
    "Tôi là Kỹ sư phần mềm (Software Engineer) mới vào công ty được 6 tháng, tôi có thể xin làm việc "
    "Full-Remote (từ xa 100%) được không? Nếu không thì tôi phải lên văn phòng những ngày nào?",
    "Mình làm dev ở công ty được nửa năm rồi thì có được xin full remote không? "
    "Nếu không được thì phải lên công ty vào những thứ nào trong tuần?",
]


def test_identifier_prefilter():
    from itertools import combinations

    from app.services.cache_service import _identifier_tokens, identifiers_conflict

    assert _identifier_tokens(REMOTE_PARAPHRASES[1]) == ["6"]  # "100%" không phải mã đối tượng
    for a, b in combinations(REMOTE_PARAPHRASES, 2):
        assert not identifiers_conflict(_identifier_tokens(a), _identifier_tokens(b))
    assert identifiers_conflict(["a305"], ["b202"])
    assert identifiers_conflict(["6"], ["2"])
    assert not identifiers_conflict(["6"], [])


def test_semantic_cache_is_a_miss_when_judge_unavailable(monkeypatch: pytest.MonkeyPatch):
    from app.services.cache_service import get_semantic_cached_reply, set_semantic_cached_reply

    fake_redis = FakeRedis()
    monkeypatch.setattr("app.services.cache_service.get_redis", lambda: fake_redis)
    set_semantic_cached_reply("scope", "Thư viện mở cửa lúc mấy giờ?", DocumentChatResponse(answer="7h"))

    monkeypatch.setattr("app.services.cache_service.judge_probability", lambda a, b, model=None: None)
    assert get_semantic_cached_reply("Mấy giờ thư viện mở cửa?", "scope") is None

    monkeypatch.setattr("app.services.cache_service.judge_probability", lambda a, b, model=None: 0.99)
    assert get_semantic_cached_reply("Mấy giờ thư viện mở cửa?", "scope").answer == "7h"


def _ollama_ready() -> bool:
    import requests

    from app.config import OLLAMA_URL, SEMANTIC_JUDGE_MODEL

    try:
        tags = requests.get(f"{OLLAMA_URL}/api/tags", timeout=2).json()
    except (requests.RequestException, ValueError):
        return False
    return any(m.get("name") == SEMANTIC_JUDGE_MODEL for m in tags.get("models", []))


@pytest.mark.skipif(not _ollama_ready(), reason="Cần Ollama chạy local với SEMANTIC_JUDGE_MODEL")
def test_semantic_judge_on_labeled_pairs():
    """Kiểm định trên bộ cặp có nhãn: không được trả nhầm (precision 100%) và nhận ra phần lớn câu đồng nghĩa."""
    import json

    from app.config import SEMANTIC_JUDGE_THRESHOLD
    from app.services.cache_service import _identifier_tokens, identifiers_conflict, judge_probability

    data = Path(__file__).parent / "data" / "semantic_cache_pairs.json"
    pairs = json.loads(data.read_text(encoding="utf-8"))["pairs"]
    false_hits, hits, positives = [], 0, 0
    for a, b, label in pairs:
        blocked = identifiers_conflict(_identifier_tokens(a), _identifier_tokens(b))
        hit = not blocked and (judge_probability(a, b) or 0.0) >= SEMANTIC_JUDGE_THRESHOLD
        if hit and not label:
            false_hits.append((a, b))
        positives += label
        hits += int(hit and label)
    assert not false_hits, f"Trả nhầm câu trả lời cho câu hỏi khác nghĩa: {false_hits}"
    assert hits / positives >= 0.9
