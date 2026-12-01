import json
import logging
import re
import sqlite3
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

SCHEMA_PATH = Path(__file__).with_name("schema.sql")
DOCUMENT_COLUMNS = "id, filename, byte_size, revision, created_at"
GENERATED_FILENAME = re.compile(r"[a-f0-9]{32}\.(md|pdf|doc|docx)")
CURRENT_SCHEMA_VERSION = 6
logger = logging.getLogger(__name__)


class RepositoryError(Exception):
    """Lỗi truy vấn hoặc trạng thái dữ liệu trong SQLite repository."""

    def __init__(self, message: str, status_code: int = 404) -> None:
        super().__init__(message)
        self.status_code = status_code


class ChatRepository:
    """Quản lý kết nối SQLite và lưu trữ hội thoại, tin nhắn, tài liệu tải lên."""

    def __init__(self, database: Path, uploads: Path) -> None:
        self.database = database
        self.uploads = uploads

    @contextmanager
    def connect(self, *, write: bool = False):
        connection = sqlite3.connect(self.database, timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:
                connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield connection
        finally:
            connection.close()

    def initialize(self) -> None:
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self.uploads.mkdir(parents=True, exist_ok=True)
        with self.connect(write=True) as db:
            is_existing = (
                db.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'documents'").fetchone()
                is not None
            )
            if not is_existing:
                db.executescript("BEGIN IMMEDIATE;\n" + SCHEMA_PATH.read_text(encoding="utf-8"))
                db.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION}")
            else:
                self._migrate_existing(db)

            stored = {row[0] for row in db.execute("SELECT storage_name FROM documents")}
            # Thu hồi file chưa kịp gắn vào DB nếu tiến trình dừng giữa một lần ghi.
            for path in self.uploads.iterdir():
                if GENERATED_FILENAME.fullmatch(path.name) and path.name not in stored:
                    self.remove_upload(path)

    @staticmethod
    def _table_columns(db: sqlite3.Connection, table: str) -> set[str]:
        return {row[1] for row in db.execute(f"PRAGMA table_info({table})")}

    def _migrate_existing(self, db: sqlite3.Connection) -> None:
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version >= CURRENT_SCHEMA_VERSION:
            return

        doc_cols = self._table_columns(db, "document_texts")
        if "pages_json" not in doc_cols:
            db.execute("ALTER TABLE document_texts ADD COLUMN pages_json TEXT")
        if "report_json" not in doc_cols:
            db.execute("ALTER TABLE document_texts ADD COLUMN report_json TEXT")
        if "embeddings_blob" not in doc_cols:
            db.execute("ALTER TABLE document_texts ADD COLUMN embeddings_blob BLOB")

        msg_cols = self._table_columns(db, "messages")
        if "read_documents_json" not in msg_cols:
            db.execute("ALTER TABLE messages ADD COLUMN read_documents_json TEXT NOT NULL DEFAULT '[]'")

        # Đảm bảo các bảng mới tồn tại trước khi migrate dữ liệu từ bản cũ.
        db.executescript(
            """BEGIN IMMEDIATE;
            CREATE TABLE IF NOT EXISTS message_attachments (
                message_id INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
                position INTEGER NOT NULL,
                document_id INTEGER REFERENCES documents(id) ON DELETE SET NULL,
                filename TEXT NOT NULL,
                byte_size INTEGER NOT NULL,
                PRIMARY KEY (message_id, position)
            );
            CREATE TABLE IF NOT EXISTS memory_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fingerprint TEXT NOT NULL UNIQUE,
                kind TEXT NOT NULL CHECK (kind IN ('document', 'note')),
                source TEXT NOT NULL,
                conversation_id INTEGER REFERENCES conversations(id) ON DELETE SET NULL,
                processing_key TEXT REFERENCES document_texts(processing_key),
                review_reason TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS memory_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_id INTEGER NOT NULL REFERENCES memory_items(id) ON DELETE CASCADE,
                text TEXT NOT NULL,
                page INTEGER,
                context TEXT NOT NULL,
                chunk_position INTEGER,
                embedding BLOB
            );
            CREATE TABLE IF NOT EXISTS memory_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                revision INTEGER NOT NULL
            );
            INSERT OR IGNORE INTO memory_state VALUES (1, 0);
            CREATE TABLE IF NOT EXISTS grounded_cache (
                conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                cache_key TEXT NOT NULL,
                response_json TEXT NOT NULL,
                PRIMARY KEY (conversation_id, cache_key)
            );
            CREATE TABLE IF NOT EXISTS memory_import_queue (
                document_id INTEGER PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE
            );"""
        )

        item_cols = self._table_columns(db, "memory_items")
        if "processing_key" not in item_cols:
            db.execute("ALTER TABLE memory_items ADD COLUMN processing_key TEXT REFERENCES document_texts(processing_key)")
        if "review_reason" not in item_cols:
            db.execute("ALTER TABLE memory_items ADD COLUMN review_reason TEXT")

        chunk_cols = self._table_columns(db, "memory_chunks")
        if "chunk_position" not in chunk_cols:
            db.execute("ALTER TABLE memory_chunks ADD COLUMN chunk_position INTEGER")
        if "embedding" not in chunk_cols:
            db.execute("ALTER TABLE memory_chunks ADD COLUMN embedding BLOB")

        if version < 3:
            self._link_legacy_memory(db)
        if version < 4:
            db.execute(
                """INSERT OR IGNORE INTO memory_import_queue
                   SELECT d.id FROM documents d WHERE NOT EXISTS (
                       SELECT 1 FROM memory_items m
                       WHERE substr(m.processing_key, instr(m.processing_key, ':') + 1)
                           = substr(d.processing_key, instr(d.processing_key, ':') + 1)
                   )"""
            )

        # Gỡ bỏ các bảng/trigger FTS5 và bảng answer_cache cũ để chuyển sang truy xuất vector E5.
        db.execute("DROP TRIGGER IF EXISTS memory_index_insert")
        db.execute("DROP TRIGGER IF EXISTS memory_index_delete")
        db.execute("DROP TABLE IF EXISTS memory_index")
        db.execute("DROP TABLE IF EXISTS answer_cache")
        db.execute("DELETE FROM grounded_cache")
        db.execute("UPDATE memory_state SET revision = revision + 1 WHERE id = 1")
        db.execute("CREATE INDEX IF NOT EXISTS chunks_by_memory ON memory_chunks(memory_id)")
        db.execute("CREATE INDEX IF NOT EXISTS memory_by_processing_key ON memory_items(processing_key)")
        db.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION}")

    @staticmethod
    def _link_legacy_memory(db: sqlite3.Connection) -> None:
        for processed in db.execute("SELECT processing_key, chunks_json FROM document_texts"):
            key = processed["processing_key"]
            old_fingerprint = sha256(f"document:{key}".encode()).hexdigest()
            item = db.execute(
                "SELECT id FROM memory_items WHERE kind = 'document' AND fingerprint = ?",
                (old_fingerprint,),
            ).fetchone()
            if item is None:
                continue
            rows = db.execute(
                "SELECT id, text FROM memory_chunks WHERE memory_id = ? ORDER BY id",
                (item["id"],),
            ).fetchall()
            if [row["text"] for row in rows] != [chunk["text"] for chunk in json.loads(processed["chunks_json"])]:
                continue
            identity = key.split(":", 1)[1]
            fingerprint = sha256(f"document:{identity}".encode()).hexdigest()
            if db.execute("SELECT 1 FROM memory_items WHERE fingerprint = ?", (fingerprint,)).fetchone():
                continue
            db.execute(
                "UPDATE memory_items SET fingerprint = ?, processing_key = ? WHERE id = ?",
                (fingerprint, key, item["id"]),
            )
            db.executemany(
                "UPDATE memory_chunks SET text = '', chunk_position = ? WHERE id = ?",
                [(position, row["id"]) for position, row in enumerate(rows)],
            )

    def list_conversations(self) -> list[dict]:
        with self.connect() as db:
            return [dict(row) for row in db.execute("SELECT id, title, created_at FROM conversations ORDER BY id DESC")]

    def create_conversation(self, title: str) -> dict:
        with self.connect(write=True) as db:
            cursor = db.execute("INSERT INTO conversations (title) VALUES (?)", (title,))
            return dict(self.require_conversation(db, cursor.lastrowid))

    def get_conversation(self, conversation_id: int) -> dict:
        with self.connect() as db:
            conversation = dict(self.require_conversation(db, conversation_id))
            attachments: dict[int, list[dict]] = {}
            for attachment in db.execute(
                """SELECT a.message_id, a.document_id, a.filename, a.byte_size
                   FROM message_attachments a JOIN messages m ON m.id = a.message_id
                   WHERE m.conversation_id = ? ORDER BY a.position""",
                (conversation_id,),
            ):
                item = dict(attachment)
                attachments.setdefault(item.pop("message_id"), []).append(item)
            rows = db.execute(
                """SELECT id, role, content, sources_json, read_documents_json, created_at
                   FROM messages WHERE conversation_id = ? ORDER BY id""",
                (conversation_id,),
            )
            messages = []
            for row in rows:
                message = dict(row)
                message["sources"] = json.loads(message.pop("sources_json"))
                message["read_documents"] = json.loads(message.pop("read_documents_json"))
                message["attachments"] = attachments.get(message["id"], [])
                messages.append(message)
            return {**conversation, "messages": messages}

    def rename_conversation(self, conversation_id: int, title: str) -> dict:
        with self.connect(write=True) as db:
            self.require_conversation(db, conversation_id)
            db.execute("UPDATE conversations SET title = ? WHERE id = ?", (title, conversation_id))
            return dict(self.require_conversation(db, conversation_id))

    def delete_conversation(self, conversation_id: int) -> None:
        with self.connect(write=True) as db:
            self.require_conversation(db, conversation_id)
            db.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))

    def get_processed_document(self, processing_key: str) -> sqlite3.Row | None:
        with self.connect() as db:
            return db.execute("SELECT * FROM document_texts WHERE processing_key = ?", (processing_key,)).fetchone()

    def save_document(
        self,
        filename: str,
        extension: str,
        content: bytes,
        processed: dict,
        *,
        reuse: bool = False,
        needs_review: bool = False,
    ) -> dict:
        storage_name = f"{uuid4().hex}{extension}"
        path = self.uploads / storage_name
        created_file = False
        try:
            with self.connect(write=True) as db:
                self.save_processed_document(db, processed)
                if reuse:
                    existing = db.execute(
                        """SELECT d.* FROM documents d JOIN document_texts t USING(processing_key)
                           WHERE t.content_sha256 = ? AND lower(d.storage_name) LIKE ? ORDER BY d.id""",
                        (processed["content_sha256"], "%" + extension),
                    )
                    for item in existing:
                        if not (self.uploads / item["storage_name"]).is_file():
                            continue
                        if not needs_review and item["processing_key"] != processed["processing_key"]:
                            db.execute(
                                "UPDATE documents SET processing_key = ?, revision = revision + 1 WHERE id = ?",
                                (processed["processing_key"], item["id"]),
                            )
                            self.delete_unused_text(db, item["processing_key"])
                        elif needs_review and item["processing_key"] != processed["processing_key"]:
                            self.delete_unused_text(db, processed["processing_key"])
                        return dict(
                            db.execute(
                                f"SELECT {DOCUMENT_COLUMNS}, processing_key FROM documents WHERE id = ?",
                                (item["id"],),
                            ).fetchone()
                        )
                with path.open("xb") as file:
                    created_file = True
                    file.write(content)
                cursor = db.execute(
                    "INSERT INTO documents (filename, storage_name, byte_size, processing_key) VALUES (?, ?, ?, ?)",
                    (filename, storage_name, len(content), processed["processing_key"]),
                )
                result = db.execute(
                    f"SELECT {DOCUMENT_COLUMNS}, processing_key FROM documents WHERE id = ?",
                    (cursor.lastrowid,),
                ).fetchone()
        except Exception:
            if created_file:
                self.remove_upload(path)
            raise
        return dict(result)

    @staticmethod
    def save_processed_document(db: sqlite3.Connection, processed: dict, *, refresh: bool = False) -> None:
        conflict = (
            """DO UPDATE SET extracted_text = excluded.extracted_text, chunks_json = excluded.chunks_json,
               pages_json = excluded.pages_json, report_json = excluded.report_json,
               embeddings_blob = excluded.embeddings_blob"""
            if refresh
            else "DO NOTHING"
        )
        db.execute(
            f"""INSERT INTO document_texts
                    (processing_key, content_sha256, extracted_text, chunks_json, pages_json, report_json, embeddings_blob)
                VALUES (:processing_key, :content_sha256, :extracted_text, :chunks_json, :pages_json, :report_json, :embeddings_blob)
                ON CONFLICT(processing_key) {conflict}""",
            processed,
        )

    @staticmethod
    def require_conversation(db: sqlite3.Connection, conversation_id: int) -> sqlite3.Row:
        row = db.execute(
            "SELECT id, title, created_at FROM conversations WHERE id = ?",
            (conversation_id,),
        ).fetchone()
        if row is None:
            raise RepositoryError("Không tìm thấy cuộc trò chuyện.")
        return row

    @staticmethod
    def require_document(db: sqlite3.Connection, document_id: int) -> sqlite3.Row:
        row = db.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
        if row is None:
            raise RepositoryError("Không tìm thấy tài liệu.")
        return row

    @staticmethod
    def delete_unused_text(db: sqlite3.Connection, processing_key: str) -> None:
        db.execute(
            """DELETE FROM document_texts WHERE processing_key = ?
               AND NOT EXISTS (SELECT 1 FROM documents WHERE processing_key = ?)
               AND NOT EXISTS (SELECT 1 FROM memory_items WHERE processing_key = ?)""",
            (processing_key, processing_key, processing_key),
        )

    @staticmethod
    def remove_upload(path: Path) -> None:
        if GENERATED_FILENAME.fullmatch(path.name):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                logger.warning("Chưa xóa được file gốc %s, sẽ thử lại khi khởi động.", path.name)
