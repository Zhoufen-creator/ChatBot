import json
from threading import RLock

import numpy as np

from app.models.chat import DocumentChatResponse, DocumentRead
from app.rag.embedding import decode_vector, embed_query, encode_vector
from app.rag.text_utils import normalized_words
from app.repositories.chat_repository import ChatRepository, RepositoryError

memory_lock = RLock()
_recall_cache_lock = RLock()
_recall_cache: dict[str, tuple[int, list[dict], np.ndarray]] = {}

# Tài liệu dùng chung văn bản với thư viện document_texts; ghi chú giữ văn bản trực tiếp trong memory_chunks.
CHUNK_TEXT = """CASE WHEN i.processing_key IS NULL THEN c.text
    ELSE json_extract(d.chunks_json, '$[' || c.chunk_position || '].text') END"""


class MemoryRepository:
    """Quản lý kho kiến thức dùng chung và vector E5 trong SQLite."""

    def __init__(self, chat: ChatRepository) -> None:
        self.chat = chat

    def list_items(self, query: str = "") -> list[dict]:
        """Liệt kê mục Memory; nếu có từ khóa tìm kiếm thì lọc theo tên nguồn và độ tương đồng E5."""
        cleaned = query.strip()
        with self.chat.connect() as db:
            rows = [
                dict(row, status="needs_review" if row["review_reason"] else "learned")
                for row in db.execute(
                    """SELECT i.id, i.kind, i.source, i.created_at, i.review_reason, count(c.id) AS chunk_count
                       FROM memory_items i LEFT JOIN memory_chunks c ON c.memory_id = i.id
                       GROUP BY i.id ORDER BY i.id DESC"""
                )
            ]
            if not cleaned or not rows:
                return rows

            folded_query = " ".join(normalized_words(cleaned))
            chunk_rows = db.execute(
                f"""SELECT c.memory_id, {CHUNK_TEXT} AS text, c.embedding
                    FROM memory_chunks c
                    JOIN memory_items i ON i.id = c.memory_id
                    LEFT JOIN document_texts d ON d.processing_key = i.processing_key
                    WHERE c.embedding IS NOT NULL AND i.review_reason IS NULL"""
            ).fetchall()

        direct_hits: set[int] = set()
        for item in rows:
            folded_source = " ".join(normalized_words(item["source"]))
            if folded_query and folded_query in folded_source:
                direct_hits.add(item["id"])

        best_scores: dict[int, float] = {}
        if chunk_rows:
            query_vec = embed_query(cleaned)
            vectors = np.vstack([decode_vector(row["embedding"]) for row in chunk_rows])
            scores = vectors @ query_vec
            for row, score in zip(chunk_rows, scores):
                memory_id = row["memory_id"]
                score_val = float(score)
                if score_val > best_scores.get(memory_id, -1.0):
                    best_scores[memory_id] = score_val
                if folded_query and folded_query in " ".join(normalized_words(row["text"])):
                    direct_hits.add(memory_id)

        matched = [
            item
            for item in rows
            if item["id"] in direct_hits or best_scores.get(item["id"], -1.0) >= 0.78
        ]
        if not matched and best_scores:
            top_ids = {
                mid for mid, score in sorted(best_scores.items(), key=lambda x: x[1], reverse=True)[:5] if score >= 0.72
            }
            matched = [item for item in rows if item["id"] in top_ids]

        matched.sort(
            key=lambda item: (item["id"] in direct_hits, best_scores.get(item["id"], 0.0), item["id"]),
            reverse=True,
        )
        return matched

    def get_item(self, memory_id: int) -> dict:
        with self.chat.connect() as db:
            row = db.execute(
                """SELECT i.id, i.kind, i.source, i.created_at, i.review_reason, d.extracted_text, d.report_json,
                          i.processing_key IS NOT NULL AS can_reprocess
                   FROM memory_items i LEFT JOIN document_texts d ON d.processing_key = i.processing_key
                   WHERE i.id = ?""",
                (memory_id,),
            ).fetchone()
            if row is None:
                raise RepositoryError("Không tìm thấy mục Memory.")
            chunks = db.execute(
                f"""SELECT {CHUNK_TEXT} AS text, c.page FROM memory_chunks c
                    JOIN memory_items i ON i.id = c.memory_id
                    LEFT JOIN document_texts d ON d.processing_key = i.processing_key
                    WHERE c.memory_id = ? ORDER BY c.id""",
                (memory_id,),
            )
            item = dict(row, status="needs_review" if row["review_reason"] else "learned")
            item["pages"] = json.loads(item.pop("report_json") or "[]")
            item["chunks"] = [dict(chunk) for chunk in chunks]
            return item

    def recall_all(self) -> tuple[int, list[dict], np.ndarray]:
        """Lấy toàn bộ đoạn kiến thức đã học kèm ma trận vector E5 (có cache theo revision trong RAM)."""
        db_key = str(self.chat.database.resolve())
        with self.chat.connect() as db:
            version = self.revision(db)
            with _recall_cache_lock:
                cached = _recall_cache.get(db_key)
                if cached is not None and cached[0] == version:
                    return cached[0], list(cached[1]), cached[2]

            rows = db.execute(
                f"""SELECT i.id AS memory_id, i.source, {CHUNK_TEXT} AS text, c.page, c.context,
                           substr(d.extracted_text, 1, 1000) AS heading, c.embedding
                    FROM memory_chunks c
                    JOIN memory_items i ON i.id = c.memory_id
                    LEFT JOIN document_texts d ON d.processing_key = i.processing_key
                    WHERE i.review_reason IS NULL AND c.embedding IS NOT NULL
                    ORDER BY c.id"""
            ).fetchall()

        if not rows:
            empty = np.empty((0, 0), dtype=np.float32)
            with _recall_cache_lock:
                if len(_recall_cache) >= 8:
                    _recall_cache.clear()
                _recall_cache[db_key] = (version, [], empty)
            return version, [], empty

        records = []
        vectors = []
        for row in rows:
            item = dict(row)
            vectors.append(decode_vector(item.pop("embedding")))
            records.append(item)
        matrix = np.vstack(vectors)
        matrix.flags.writeable = False
        with _recall_cache_lock:
            if len(_recall_cache) >= 8:
                _recall_cache.clear()
            _recall_cache[db_key] = (version, records, matrix)
        return version, list(records), matrix

    def conversation_history(self, conversation_id: int, limit: int = 8) -> list[dict[str, str]]:
        """Lấy lịch sử các lượt chat gần nhất cho chế độ chat thường."""
        with self.chat.connect() as db:
            rows = db.execute(
                """SELECT role, content FROM messages
                   WHERE conversation_id = ? AND content != ''
                   ORDER BY id DESC LIMIT ?""",
                (conversation_id, limit),
            ).fetchall()
        return [{"role": row["role"], "content": row["content"]} for row in reversed(rows)]

    def cached(self, conversation_id: int, cache_key: str | None) -> str | None:
        if cache_key is None:
            return None
        with self.chat.connect() as db:
            row = db.execute(
                "SELECT response_json FROM grounded_cache WHERE conversation_id = ? AND cache_key = ?",
                (conversation_id, cache_key),
            ).fetchone()
            return row[0] if row else None

    def verify_revision(self, expected: int | None) -> None:
        if expected is not None:
            with self.chat.connect() as db:
                self.check_revision(db, expected)

    def current_revision(self) -> int:
        with self.chat.connect() as db:
            return self.revision(db)

    def document_review(self, processing_key: str) -> str | None:
        with self.chat.connect() as db:
            row = db.execute(
                """SELECT review_reason FROM memory_items
                   WHERE substr(processing_key, instr(processing_key, ':') + 1) = ?""",
                (processing_key.split(":", 1)[1],),
            ).fetchone()
            return row[0] if row else None

    def forget(self, memory_id: int | None = None) -> None:
        with memory_lock, self.chat.connect(write=True) as db:
            keys = [
                row[0]
                for row in db.execute(
                    "SELECT processing_key FROM memory_items WHERE processing_key IS NOT NULL AND (? IS NULL OR id = ?)",
                    (memory_id, memory_id),
                )
            ]
            if memory_id is None:
                db.execute("DELETE FROM memory_items")
                db.execute("DELETE FROM memory_import_queue")
            elif not db.execute("DELETE FROM memory_items WHERE id = ?", (memory_id,)).rowcount:
                raise RepositoryError("Không tìm thấy mục Memory.")

            condition = "json_extract(value, '$.memory_id') IS NOT NULL"
            params: tuple = ()
            if memory_id is not None:
                condition = "json_extract(value, '$.memory_id') = ?"
                params = (memory_id, memory_id)
            db.execute(
                f"""UPDATE messages SET sources_json = (
                        SELECT json_group_array(json(value)) FROM json_each(sources_json)
                        WHERE ( {condition} ) IS NOT TRUE
                    ) WHERE EXISTS (SELECT 1 FROM json_each(sources_json) WHERE {condition})""",
                params,
            )
            for key in keys:
                identity = key.split(":", 1)[1]
                db.execute(
                    """DELETE FROM memory_import_queue WHERE document_id IN (
                           SELECT id FROM documents WHERE substr(processing_key, instr(processing_key, ':') + 1) = ?
                       )""",
                    (identity,),
                )
                self.chat.delete_unused_text(db, key)
            self.invalidate(db)

    def pending_imports(self) -> list[int]:
        with self.chat.connect() as db:
            return [row[0] for row in db.execute("SELECT document_id FROM memory_import_queue ORDER BY document_id")]

    def finish_import(self, document_id: int, item: dict) -> None:
        with memory_lock, self.chat.connect(write=True) as db:
            pending = db.execute("DELETE FROM memory_import_queue WHERE document_id = ?", (document_id,))
            if pending.rowcount:
                self.learn_items(db, None, [item])

    def chunks_missing_embeddings(self) -> dict[str, list[dict]]:
        """Tìm các mục Memory từ DB cũ chưa có vector E5 (hoặc note cũ chưa nhúng vector)."""
        with self.chat.connect() as db:
            rows = db.execute(
                f"""SELECT c.id AS chunk_id, c.memory_id, i.source, i.processing_key,
                           {CHUNK_TEXT} AS text, c.context
                    FROM memory_chunks c
                    JOIN memory_items i ON i.id = c.memory_id
                    LEFT JOIN document_texts d ON d.processing_key = i.processing_key
                    WHERE c.embedding IS NULL AND i.review_reason IS NULL
                    ORDER BY c.id"""
            ).fetchall()
        grouped: dict[str, list[dict]] = {}
        for row in rows:
            key = f"doc:{row['processing_key']}" if row["processing_key"] else f"note:{row['memory_id']}"
            grouped.setdefault(key, []).append(dict(row))
        return grouped

    def save_chunk_embeddings(self, pairs: list[tuple[int, np.ndarray]], processing_key: str | None = None, matrix_blob: bytes | None = None) -> None:
        with memory_lock, self.chat.connect(write=True) as db:
            db.executemany(
                "UPDATE memory_chunks SET embedding = ? WHERE id = ?",
                [(encode_vector(vec), chunk_id) for chunk_id, vec in pairs],
            )
            if processing_key and matrix_blob is not None:
                db.execute(
                    "UPDATE document_texts SET embeddings_blob = ? WHERE processing_key = ?",
                    (matrix_blob, processing_key),
                )
            self.invalidate(db)

    def learn_upload(self, item: dict, conversation_id: int | None = None) -> int:
        with memory_lock, self.chat.connect(write=True) as db:
            self.learn_items(db, conversation_id, [item])
            row = db.execute("SELECT id FROM memory_items WHERE fingerprint = ?", (item["fingerprint"],)).fetchone()
            return row["id"]

    def save_turn(
        self,
        conversation_id: int,
        question: str,
        reply: DocumentChatResponse,
        attachments: list[dict],
        expected_revision: int | None = None,
        cache_key: str | None = None,
        learned: list[dict] | None = None,
        read_documents: list[DocumentRead] | None = None,
    ) -> None:
        with self.chat.connect(write=True) as db:
            self.chat.require_conversation(db, conversation_id)
            self.check_revision(db, expected_revision)
            for attachment in attachments:
                current = self.chat.require_document(db, attachment["document_id"])
                if current["revision"] != attachment["revision"]:
                    raise RepositoryError("Tệp đã đổi trong lúc xử lý. Hãy gửi lại.", 409)
            if learned:
                warning = reply.answer
                items = list({item["fingerprint"]: item for item in learned}.values())
                trusted = [item for item in items if not item.get("review_reason")]
                added = self.learn_items(db, conversation_id, trusted)
                self.learn_items(db, conversation_id, [item for item in items if item.get("review_reason")])
                existing = len(trusted) - added
                reply.answer = f"Đã lưu {added} mục tài liệu." if added else ""
                if existing:
                    reply.answer = f"{reply.answer} {existing} mục đã được lưu trước đó.".strip()
                if warning:
                    reply.answer = f"{reply.answer}\n{warning}".strip()

            user_id = db.execute(
                "INSERT INTO messages (conversation_id, role, content) VALUES (?, 'user', ?)",
                (conversation_id, question),
            ).lastrowid
            db.executemany(
                """INSERT INTO message_attachments (message_id, position, document_id, filename, byte_size)
                   VALUES (?, ?, ?, ?, ?)""",
                [
                    (user_id, index, item["document_id"], item["filename"], item["byte_size"])
                    for index, item in enumerate(attachments)
                ],
            )
            db.execute(
                """INSERT INTO messages (conversation_id, role, content, sources_json, read_documents_json)
                   VALUES (?, 'assistant', ?, ?, ?)""",
                (
                    conversation_id,
                    reply.answer,
                    json.dumps([item.model_dump() for item in reply.sources], ensure_ascii=False),
                    json.dumps([item.model_dump() for item in read_documents or []], ensure_ascii=False),
                ),
            )
            if cache_key and reply.answer.strip():
                db.execute(
                    "INSERT OR IGNORE INTO grounded_cache (conversation_id, cache_key, response_json) VALUES (?, ?, ?)",
                    (conversation_id, cache_key, reply.model_dump_json()),
                )

    def learn_items(self, db, conversation_id: int | None, items: list[dict], *, refresh: bool = False) -> int:
        added = 0
        changed = False
        for item in items:
            key = item.get("processing_key")
            reason = item.get("review_reason")
            existing = db.execute(
                "SELECT id, processing_key, review_reason FROM memory_items WHERE fingerprint = ?",
                (item["fingerprint"],),
            ).fetchone()
            if existing is not None:
                if key is None or (
                    not refresh and existing["processing_key"] == key and existing["review_reason"] == reason
                ):
                    continue
                memory_id = existing["id"]
                if reason and not refresh:
                    db.execute("UPDATE memory_items SET review_reason = ? WHERE id = ?", (reason, memory_id))
                    self.bump_document_revisions(db, key)
                    changed = True
                    continue
                db.execute(
                    "UPDATE memory_items SET processing_key = ?, review_reason = ? WHERE id = ?",
                    (key, reason, memory_id),
                )
                db.execute("DELETE FROM memory_chunks WHERE memory_id = ?", (memory_id,))
                if existing["processing_key"] is not None:
                    self.chat.delete_unused_text(db, existing["processing_key"])
            else:
                memory_id = db.execute(
                    """INSERT INTO memory_items (fingerprint, kind, source, conversation_id, processing_key, review_reason)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (item["fingerprint"], item["kind"], item["source"], conversation_id, key, reason),
                ).lastrowid
                added += 1

            db.executemany(
                """INSERT INTO memory_chunks (memory_id, text, page, context, chunk_position, embedding)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                [
                    (
                        memory_id,
                        "" if key else chunk.text,
                        chunk.page,
                        chunk.context,
                        position if key else None,
                        encode_vector(vector) if vector is not None else None,
                    )
                    for position, (chunk, vector) in enumerate(item["chunks"])
                ],
            )
            changed = True
        if changed:
            self.invalidate(db)
        return added

    @staticmethod
    def bump_document_revisions(db, processing_key: str) -> None:
        db.execute(
            """UPDATE documents SET revision = revision + 1
               WHERE substr(processing_key, instr(processing_key, ':') + 1) = ?""",
            (processing_key.split(":", 1)[1],),
        )

    def reprocess_source(self, memory_id: int) -> dict:
        with self.chat.connect() as db:
            result = db.execute(
                """SELECT i.fingerprint, i.processing_key, i.source, t.content_sha256, d.storage_name
                   FROM memory_items i LEFT JOIN document_texts t ON t.processing_key = i.processing_key
                   LEFT JOIN documents d ON substr(d.processing_key, instr(d.processing_key, ':') + 1)
                       = substr(i.processing_key, instr(i.processing_key, ':') + 1)
                   WHERE i.id = ? ORDER BY d.id LIMIT 1""",
                (memory_id,),
            ).fetchone()
            if result is None:
                raise RepositoryError("Không tìm thấy mục Memory.")
            if result["processing_key"] is None:
                raise RepositoryError("Mục Memory này không liên kết với tệp gốc.", 400)
            return dict(result, revision=self.revision(db))

    def finish_reprocessing(
        self,
        memory_id: int,
        original: dict,
        processed: dict | None,
        item: dict | None,
        warning: str | None,
    ) -> None:
        old_key = original["processing_key"]
        with memory_lock, self.chat.connect(write=True) as db:
            self.check_revision(db, original["revision"])
            if not db.execute(
                "SELECT 1 FROM memory_items WHERE id = ? AND processing_key = ?",
                (memory_id, old_key),
            ).fetchone():
                raise RepositoryError("Mục Memory đã thay đổi. Hãy tải lại danh sách.", 409)
            if warning:
                db.execute("UPDATE memory_items SET review_reason = ? WHERE id = ?", (warning, memory_id))
                self.bump_document_revisions(db, old_key)
                self.invalidate(db)
                return
            key = processed["processing_key"]
            self.chat.save_processed_document(db, processed, refresh=True)
            document_keys = [
                row[0]
                for row in db.execute(
                    """SELECT DISTINCT processing_key FROM documents
                       WHERE substr(processing_key, instr(processing_key, ':') + 1) = ?""",
                    (old_key.split(":", 1)[1],),
                )
            ]
            db.execute(
                """UPDATE documents SET processing_key = ?, revision = revision + 1
                   WHERE substr(processing_key, instr(processing_key, ':') + 1) = ?""",
                (key, old_key.split(":", 1)[1]),
            )
            self.learn_items(db, None, [item], refresh=True)
            for unused in document_keys:
                self.chat.delete_unused_text(db, unused)

    @staticmethod
    def revision(db) -> int:
        return db.execute("SELECT revision FROM memory_state WHERE id = 1").fetchone()[0]

    def check_revision(self, db, expected: int | None) -> None:
        if expected is not None and self.revision(db) != expected:
            raise RepositoryError("Memory đã thay đổi trong lúc xử lý. Hãy gửi lại câu hỏi.", 409)

    @staticmethod
    def invalidate(db) -> None:
        db.execute("UPDATE memory_state SET revision = revision + 1 WHERE id = 1")
        db.execute("DELETE FROM grounded_cache")
