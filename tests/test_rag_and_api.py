import json
import sqlite3
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from docx import Document
from fastapi.testclient import TestClient

from app.config import NO_EVIDENCE
from app.main import app
from app.rag.embedding import embed_passages, embed_query
from app.repositories.chat_repository import ChatRepository
from app.repositories.memory_repository import MemoryRepository
from app.services.memory_service import sync_legacy_documents


def test_e5_embedding_semantic_retrieval():
    passages = [
        "Nội quy thư viện - Giờ phục vụ\nThư viện mở cửa từ 07:30 sáng đến 21:00 tối tất cả các ngày trong tuần.",
        "Hướng dẫn phòng lab - Bảo trì thiết bị\nKhi máy tính hoặc máy chiếu gặp sự cố kỹ thuật, hãy gọi số nội bộ 305 để được sửa chữa.",
        "Thông tin tuyển sinh - Học bổng\nSinh viên có điểm trung bình từ 3.6/4.0 sẽ được xét cấp học bổng khuyến khích học tập.",
    ]
    vectors = embed_passages(passages)
    assert vectors.shape[0] == 3
    assert vectors.dtype == np.float32

    q_vec = embed_query("Thời gian hoạt động của thư viện là mấy giờ?")
    scores = vectors @ q_vec
    assert int(np.argmax(scores)) == 0

    q_vec_2 = embed_query("Thiết bị bị hỏng thì liên hệ số nào?")
    scores_2 = vectors @ q_vec_2
    assert int(np.argmax(scores_2)) == 1

    q_vec_3 = embed_query("Điều kiện điểm để nhận hỗ trợ tài chính học tập?")
    scores_3 = vectors @ q_vec_3
    assert int(np.argmax(scores_3)) == 2


def test_sqlite_migration_from_legacy_v5_fts_database(tmp_path: Path):
    db_path = tmp_path / "chatbox.sqlite3"
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    # Tạo DB giả lập cấu trúc v5 cũ (có FTS5 memory_index và answer_cache).
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE document_texts (
            processing_key TEXT PRIMARY KEY,
            content_sha256 TEXT NOT NULL,
            extracted_text TEXT NOT NULL,
            chunks_json TEXT NOT NULL,
            pages_json TEXT,
            report_json TEXT
        );
        CREATE TABLE documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            storage_name TEXT NOT NULL UNIQUE,
            byte_size INTEGER NOT NULL,
            revision INTEGER NOT NULL DEFAULT 1,
            processing_key TEXT NOT NULL REFERENCES document_texts(processing_key),
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            document_id INTEGER REFERENCES documents(id) ON DELETE SET NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
            role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
            content TEXT NOT NULL,
            document_id INTEGER REFERENCES documents(id) ON DELETE SET NULL,
            sources_json TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            read_documents_json TEXT NOT NULL DEFAULT '[]'
        );
        CREATE TABLE answer_cache (
            conversation_id INTEGER NOT NULL,
            document_id INTEGER NOT NULL,
            cache_key TEXT NOT NULL,
            response_json TEXT NOT NULL,
            PRIMARY KEY (conversation_id, document_id, cache_key)
        );
        CREATE TABLE message_attachments (
            message_id INTEGER NOT NULL,
            position INTEGER NOT NULL,
            document_id INTEGER,
            filename TEXT NOT NULL,
            byte_size INTEGER NOT NULL,
            PRIMARY KEY (message_id, position)
        );
        CREATE TABLE memory_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fingerprint TEXT NOT NULL UNIQUE,
            kind TEXT NOT NULL,
            source TEXT NOT NULL,
            conversation_id INTEGER,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            processing_key TEXT,
            review_reason TEXT
        );
        CREATE TABLE memory_chunks (
            id INTEGER PRIMARY KEY,
            memory_id INTEGER NOT NULL,
            text TEXT NOT NULL,
            page INTEGER,
            context TEXT NOT NULL,
            terms TEXT NOT NULL,
            chunk_position INTEGER
        );
        CREATE VIRTUAL TABLE memory_index USING fts5(terms, content='memory_chunks', content_rowid='id');
        CREATE TRIGGER memory_index_insert AFTER INSERT ON memory_chunks BEGIN
            INSERT INTO memory_index(rowid, terms) VALUES (new.id, new.terms);
        END;
        CREATE TRIGGER memory_index_delete AFTER DELETE ON memory_chunks BEGIN
            INSERT INTO memory_index(memory_index, rowid, terms) VALUES ('delete', old.id, old.terms);
        END;
        CREATE TABLE memory_state (id INTEGER PRIMARY KEY CHECK (id = 1), revision INTEGER NOT NULL);
        INSERT INTO memory_state VALUES (1, 1);
        CREATE TABLE grounded_cache (conversation_id INTEGER NOT NULL, cache_key TEXT NOT NULL, response_json TEXT NOT NULL);
        CREATE TABLE memory_import_queue (document_id INTEGER PRIMARY KEY);
        INSERT INTO memory_items (id, fingerprint, kind, source) VALUES (1, 'note-fp', 'note', 'Hội thoại #1');
        INSERT INTO memory_chunks (id, memory_id, text, page, context, terms)
        VALUES (1, 1, 'Mã truy cập phòng lab là LAB-2026.', NULL, 'Hội thoại #1', 'ma truy cap phong lab la lab 2026');
        PRAGMA user_version = 5;
        """
    )
    conn.close()

    repo = ChatRepository(db_path, uploads_dir)
    repo.initialize()
    sync_legacy_documents(repo)

    with repo.connect() as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 6
        assert db.execute("SELECT name FROM sqlite_master WHERE name = 'memory_index'").fetchone() is None
        assert db.execute("SELECT name FROM sqlite_master WHERE name = 'answer_cache'").fetchone() is None

    version, rows, matrix = MemoryRepository(repo).recall_all()
    assert version >= 1
    assert len(rows) == 1
    assert matrix.shape[0] == 1


def test_api_end_to_end_with_mocked_groq(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CHATBOX_DATA_DIR", str(tmp_path))

    def fake_call_groq(messages, *, temperature=0.0, max_tokens=2000):
        prompt = messages[-1]["content"]
        if "CÂU HỎI:" not in prompt:
            return "Xin chào! Tôi có thể giúp gì cho bạn?"
        if "Mật khẩu Wi-Fi" in prompt:
            return NO_EVIDENCE
        if "36" in prompt or "bao nhiêu máy" in prompt.lower() or "vi tính" in prompt.lower():
            return "Phòng máy A305 có 36 máy tính dành cho sinh viên [1]."
        return "Phòng máy A305 mở cửa từ 07:30 đến 17:00 từ thứ Hai đến thứ Sáu [1]."

    monkeypatch.setattr("app.rag.generation.call_groq", fake_call_groq)

    demo_md = Path(__file__).resolve().parents[1] / "demo" / "phong-may.md"

    with TestClient(app) as client:
        version = client.get("/api/version")
        assert version.status_code == 200
        assert version.json()["retrieval"].startswith("e5-")

        conv = client.post("/api/conversations", json={"title": "Kiểm thử RAG"}).json()
        conv_id = conv["id"]

        # 1. Hỏi đáp có đính kèm Markdown -> trả lời trực tiếp, không chèn ký hiệu [1] hay lặp lại câu hỏi.
        resp = client.post(
            f"/api/conversations/{conv_id}/turns",
            data={"question": "Phòng máy A305 có bao nhiêu máy vi tính?", "mode": "grounded"},
            files=[("files", ("phong-may.md", demo_md.read_bytes(), "text/markdown"))],
        )
        assert resp.status_code == 200
        body = resp.json()
        assert "36 máy tính" in body["answer"]
        assert "[1]" not in body["answer"]
        assert body["sources"] == []

        # 2. Hỏi lại câu không có trong tài liệu -> trả NO_EVIDENCE và sources rỗng.
        missing = client.post(
            f"/api/conversations/{conv_id}/turns",
            data={"question": "Mật khẩu Wi-Fi của trường là gì?", "mode": "grounded"},
        )
        assert missing.status_code == 200
        assert missing.json()["answer"] == NO_EVIDENCE
        assert missing.json()["sources"] == []

        # 3. Lệnh ghi nhớ và lệnh đọc nguyên văn tài liệu Word.
        note = client.post(
            f"/api/conversations/{conv_id}/turns",
            data={"question": "Ghi nhớ rằng: Mật khẩu máy in là PRINT-99", "mode": "grounded"},
        )
        assert note.status_code == 200
        assert "Đã lưu 1 mục tài liệu" in note.json()["answer"]

        doc = Document()
        doc.add_heading("Thông báo", level=1)
        doc.add_paragraph("Phòng máy B202 có 24 máy tính.")
        doc_buf = BytesIO()
        doc.save(doc_buf)

        read_resp = client.post(
            f"/api/conversations/{conv_id}/turns",
            data={"question": "Đọc toàn bộ nội dung của tệp này", "mode": "grounded"},
            files=[("files", ("phong-b202.docx", doc_buf.getvalue(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document"))],
        )
        assert read_resp.status_code == 200
        assert read_resp.json()["read_documents"][0]["filename"] == "phong-b202.docx"
        assert "24 máy tính" in read_resp.json()["read_documents"][0]["sections"][0]["text"]

        # 4. Câu hỏi so sánh tổng số liệu giữa A305 (36 máy) và B202 (24 máy) -> tính toán xác định = 60 máy.
        compare = client.post(
            f"/api/conversations/{conv_id}/turns",
            data={"question": "Tính tổng số lượng máy tính của A305 và B202", "mode": "grounded"},
        )
        assert compare.status_code == 200
        assert "Tổng: 60 máy." in compare.json()["answer"]

        # 5. Tìm kiếm Memory bằng ngữ nghĩa / tên tệp và xóa Memory.
        mem_items = client.get("/api/memory", params={"q": "máy in"}).json()
        assert any(item["kind"] == "note" for item in mem_items)

        # 6. Chat thường (không đính kèm, mode=normal).
        normal = client.post(
            f"/api/conversations/{conv_id}/turns",
            data={"question": "Chào bạn", "mode": "normal"},
        )
        assert normal.status_code == 200
        assert "Xin chào" in normal.json()["answer"]

        # 7. Xóa toàn bộ Memory và kiểm tra lịch sử hội thoại.
        assert client.delete("/api/memory").status_code == 204
        assert client.get("/api/memory").json() == []
        detail = client.get(f"/api/conversations/{conv_id}").json()
        assert len(detail["messages"]) >= 10

        # 8. Upload trực tiếp vào Memory qua /api/memory/upload và kiểm tra UI HTML/static.
        up = client.post(
            "/api/memory/upload",
            files=[("files", ("phong-may.md", demo_md.read_bytes(), "text/markdown"))],
        )
        assert up.status_code == 200
        assert up.json()["items"][0]["filename"] == "phong-may.md"
        assert len(client.get("/api/memory").json()) == 1

        home = client.get("/")
        assert home.status_code == 200
        assert "RAG" not in home.text
        assert "E5" not in home.text
        assert "Groq" not in home.text
        assert "__JS_VERSION__" not in home.text
        assert client.get("/static/chat.js").status_code == 200
        assert client.get("/static/chat.css").status_code == 200

        # 9. Tạo mới và xóa cuộc trò chuyện.
        extra = client.post("/api/conversations", json={"title": "Cuộc trò chuyện phụ"}).json()
        assert client.delete(f"/api/conversations/{extra['id']}").status_code == 204
        assert all(item["id"] != extra["id"] for item in client.get("/api/conversations").json())

        # 10. Câu hỏi nhiều câu phụ thuộc nhau không bị cắt rời làm mất ngữ cảnh.
        groq_calls = 0
        original_call = fake_call_groq

        def counting_call(messages, *, temperature=0.0, max_tokens=2000):
            nonlocal groq_calls
            groq_calls += 1
            return original_call(messages, temperature=temperature, max_tokens=max_tokens)

        monkeypatch.setattr("app.rag.generation.call_groq", counting_call)
        multi = client.post(
            f"/api/conversations/{conv_id}/turns",
            data={
                "question": "Phòng máy A305 có bao nhiêu máy vi tính? Nếu đủ thì hoạt động lúc mấy giờ?",
                "mode": "grounded",
            },
        )
        assert multi.status_code == 200
        assert groq_calls == 1
        assert NO_EVIDENCE not in multi.json()["answer"]


def test_scoped_scores_with_recursive_chunks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CHATBOX_DATA_DIR", str(tmp_path))

    with TestClient(app) as client:
        conv_id = client.post("/api/conversations", json={"title": "SV5T"}).json()["id"]
        truong_md = (
            "# Tiêu chuẩn Sinh viên 5 tốt cấp Trường\n\n"
            "- Điểm học tập trung bình đạt từ 3.4/4.0 trở lên.\n"
            "- Điểm rèn luyện đạt từ 85/100 trở lên.\n"
        ).encode("utf-8")
        khoa_md = (
            "# Tiêu chuẩn Sinh viên 5 tốt cấp Khoa\n\n"
            "- Điểm học tập trung bình đạt từ 3.0/4.0 trở lên.\n"
            "- Tích cực tham gia phong trào.\n"
        ).encode("utf-8")

        resp = client.post(
            f"/api/conversations/{conv_id}/turns",
            data={"question": "So sánh điểm học tập trung bình của cấp Trường và cấp Khoa", "mode": "grounded"},
            files=[
                ("files", ("sv5t-cap-truong.md", truong_md, "text/markdown")),
                ("files", ("sv5t-cap-khoa.md", khoa_md, "text/markdown")),
            ],
        )
        assert resp.status_code == 200
        answer = resp.json()["answer"]
        assert "Cấp Trường: tối thiểu 3.4/4.0" in answer
        assert "Cấp Khoa/Viện: tối thiểu 3.0/4.0" in answer
        assert "Chênh lệch: 0.4 điểm trên thang 4.0." in answer
