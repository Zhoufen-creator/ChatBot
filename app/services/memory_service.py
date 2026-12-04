import json
import re
from hashlib import sha256

import numpy as np

from app.services.cache_service import (
    build_cache_key,
    build_scope_key,
    get_cached_reply,
    get_semantic_cached_reply,
    set_cached_reply,
    set_semantic_cached_reply,
)
from app.config import MAX_UPLOAD_BYTES, NO_EVIDENCE, ROUTER_HISTORY_MESSAGES
from app.models.chat import DocumentChatResponse, DocumentRead, DocumentSection, SavedReply
from app.rag.chunking import DocumentChunk, chunk_plain_text, with_context
from app.rag.embedding import decode_matrix, embed_passages, encode_matrix
from app.rag.generation import generate_chat_reply, generate_grounded_answer
from app.rag.retrieval import retrieve_sources
from app.rag.text_utils import is_summary_request, normalized_words
from app.repositories.chat_repository import ChatRepository
from app.repositories.memory_repository import MemoryRepository, memory_lock
from app.services.router_service import decide_route
from app.services.document_comparison import combine_evidence, comparison_for, numeric_evidence, scoped_candidates
from app.services.scoped_scores import answer_scoped_scores, score_scopes
from app.services.storage_service import (
    document_memory_item,
    extraction_warning,
    prepare_document,
    store_document,
)

FILE_COMMAND = re.compile(
    r"^(?:(?:hãy|hay)\s+)?(?:học|hoc|lưu|luu|ghi nhớ|ghi nho|nhớ|nho)\s+"
    r"(?:(?:nội dung|noi dung)\s+)?(?:cái này|cai nay|(?:tài liệu|tai lieu|tệp|tep|file)"
    r"(?:\s+(?:này|nay|đính kèm|dinh kem))?)[.!\s]*$",
    re.IGNORECASE,
)
NOTE_COMMAND = re.compile(
    r"^(?:(?:hãy|hay)\s+)?(?:ghi nhớ rằng|ghi nho rang|nhớ rằng|nho rang|học thông tin sau|hoc thong tin sau)"
    r"(?=[:：\s]|$)[\s:：,-]*(.*)$",
    re.IGNORECASE | re.DOTALL,
)
READ_COMMAND = re.compile(
    r"(?:(?:hay|vui long|ban co the) )?"
    r"(?:doc(?: nguyen van)?(?: giup (?:toi|minh|em))?|(?:hien thi|cho (?:toi|minh|em) xem)"
    r"(?: (?:toan bo )?noi dung)?) "
    r"(?:(?:nguyen van|toan bo) )?(?:noi dung )?(?:cua )?"
    r"(?:cai nay|(?:tai lieu|tep|file)(?: nay| dinh kem| nay dinh kem)?)"
    r"(?: giup (?:toi|minh|em))?(?: duoc khong| nhe)?"
)


def read_attachment(
    repo: ChatRepository,
    document_id: int,
    filename: str | None = None,
    *,
    full_text: bool = False,
) -> dict:
    """Đọc tệp đính kèm từ DB kèm các đoạn văn bản và ma trận vector E5 (nếu cần truy xuất)."""
    with repo.connect() as db:
        document = dict(repo.require_document(db, document_id))
        processed = db.execute(
            "SELECT * FROM document_texts WHERE processing_key = ?",
            (document["processing_key"],),
        ).fetchone()

    document["document_id"] = document["id"]
    document["filename"] = filename or document["filename"]
    document["review_reason"] = (
        MemoryRepository(repo).document_review(document["processing_key"]) or extraction_warning(processed)
    )
    document["heading"] = processed["extracted_text"][:1000]

    if full_text:
        document["sections"] = (
            [DocumentSection(text=text, page=page) for page, text in enumerate(json.loads(processed["pages_json"]), 1)]
            if processed["pages_json"] is not None
            else [DocumentSection(text=processed["extracted_text"])]
        )
    else:
        chunks = [DocumentChunk(**item) for item in json.loads(processed["chunks_json"])]
        vectors = decode_matrix(processed["embeddings_blob"], len(chunks))
        if not document["review_reason"] and chunks and vectors.size == 0:
            vectors = embed_passages([with_context(chunk.context, chunk.text) for chunk in chunks])
            with repo.connect(write=True) as db:
                db.execute(
                    "UPDATE document_texts SET embeddings_blob = ? WHERE processing_key = ?",
                    (encode_matrix(vectors), document["processing_key"]),
                )
        document["chunks"] = chunks
        document["embeddings"] = vectors
    return document


def reprocess_memory(repo: ChatRepository, memory_id: int) -> dict:
    """Đọc lại tệp gốc từ đĩa, tái tạo chunk và vector E5 cho mục Memory."""
    memory = MemoryRepository(repo)
    original = memory.reprocess_source(memory_id)
    processed, item = None, None
    try:
        if not original["storage_name"]:
            raise ValueError("Không tìm thấy tệp gốc để xử lý lại.")
        path = repo.uploads / original["storage_name"]
        if path.stat().st_size > MAX_UPLOAD_BYTES:
            raise ValueError("Tệp gốc vượt quá giới hạn 5 MB.")
        content = path.read_bytes()
        if sha256(content).hexdigest() != original["content_sha256"]:
            raise ValueError("Tệp gốc đã thay đổi trên đĩa. Hãy đính kèm bản mới.")
        processed = prepare_document(path.name, content)
        warning = extraction_warning(processed)
        if not warning:
            chunks = [DocumentChunk(**chunk) for chunk in json.loads(processed["chunks_json"])]
            vectors = decode_matrix(processed.get("embeddings_blob"), len(chunks))
            item = document_memory_item(original["source"], processed["processing_key"], chunks, vectors)
    except OSError:
        warning = "Không đọc được tệp gốc trên máy chủ."
    except ValueError as error:
        warning = str(error)
    memory.finish_reprocessing(memory_id, original, processed, item, warning)
    return memory.get_item(memory_id)


def sync_legacy_documents(repo: ChatRepository) -> None:
    """Nhập tài liệu tồn đọng và bổ sung vector E5 cho dữ liệu Memory từ DB cũ."""
    memory = MemoryRepository(repo)
    for document_id in memory.pending_imports():
        attachment = read_attachment(repo, document_id)
        if attachment["chunks"] or attachment["review_reason"]:
            item = document_memory_item(
                attachment["filename"],
                attachment["processing_key"],
                attachment["chunks"],
                attachment["embeddings"],
                attachment["review_reason"],
            )
            memory.finish_import(document_id, item)

    missing_groups = memory.chunks_missing_embeddings()
    for group_key, rows in missing_groups.items():
        vectors = embed_passages([with_context(row["context"], row["text"]) for row in rows])
        pairs = [(row["chunk_id"], vectors[idx]) for idx, row in enumerate(rows)]
        processing_key = group_key.removeprefix("doc:") if group_key.startswith("doc:") else None
        matrix_blob = encode_matrix(vectors) if processing_key else None
        memory.save_chunk_embeddings(pairs, processing_key=processing_key, matrix_blob=matrix_blob)


def memory_note_entry(source: str, body: str) -> dict:
    """Tạo mục ghi chú hội thoại kèm chunk và vector E5."""
    chunks = chunk_plain_text(body, source)
    vectors = embed_passages([with_context(chunk.context, chunk.text) for chunk in chunks])
    return {
        "source": source,
        "kind": "note",
        "fingerprint": sha256(f"note:{body}".encode("utf-8")).hexdigest(),
        "chunks": [(chunk, vectors[idx]) for idx, chunk in enumerate(chunks)],
    }


def grounded_answer(
    question: str,
    attachments: list[dict],
    memory_rows: list[dict],
    memory_vectors: np.ndarray,
    *,
    query_vec: np.ndarray | None = None,
) -> DocumentChatResponse:
    """Trả lời câu hỏi dựa trên tài liệu: ưu tiên tính toán số liệu xác định, sau đó E5 + Groq."""
    scopes = score_scopes(question)
    if scopes and not is_summary_request(question):
        attachment_rows = [
            {
                "source": item["filename"],
                "heading": item["heading"],
                "text": chunk.text,
                "page": chunk.page,
            }
            for item in attachments
            for chunk in item["chunks"]
        ]
        return answer_scoped_scores(question, scopes, [*memory_rows, *attachment_rows])

    plan = comparison_for(question) if not is_summary_request(question) else None
    if plan:
        results = []
        for side, entity in enumerate(plan.entities):
            subquestion = f"{plan.metric} cua {entity} la gi?"
            retrieved = retrieve_sources(subquestion, attachments, memory_rows, memory_vectors)
            candidates = scoped_candidates(plan, side, retrieved)
            result = numeric_evidence(candidates) if plan.operation != "collect" else None
            if result is None or (result.answer == NO_EVIDENCE and plan.operation in {"compare", "difference"}):
                result = generate_grounded_answer(subquestion, candidates)
            results.append(result)
        return combine_evidence(plan, results)

    candidates = retrieve_sources(question, attachments, memory_rows, memory_vectors, query_vec=query_vec)
    return generate_grounded_answer(question, candidates)


def evidence_questions(question: str) -> list[str]:
    """Chỉ tách câu hỏi ghép khi có phần kích hoạt tính toán số liệu/điểm; giữ nguyên ngữ cảnh cho LLM."""
    if is_summary_request(question):
        return [question]
    candidates = [part.strip() for part in re.split(r"(?<=\?)\s*|[;\n]+", question) if part.strip()]
    if len(candidates) > 1 and any(score_scopes(part) or comparison_for(part) for part in candidates):
        return candidates
    return [question]


def resolve_auto_mode(memory: MemoryRepository, conversation_id: int, question: str, has_files_or_command: bool) -> str:
    """Chế độ "Tự động": tệp đính kèm/lệnh Memory giữ logic cũ (tra tài liệu); còn lại để Jev quyết định."""
    if has_files_or_command:
        return "grounded"
    decision = decide_route(
        question,
        memory.conversation_history(conversation_id, ROUTER_HISTORY_MESSAGES),
        [item["source"] for item in memory.list_items() if item["status"] == "learned"],
    )
    return "grounded" if decision.use_rag else "normal"


def send_turn(
    repo: ChatRepository,
    conversation_id: int,
    question: str,
    mode: str,
    uploads: list[tuple[str, bytes]],
    document_ids: list[int],
) -> SavedReply:
    """Xử lý một lượt hội thoại hoàn chỉnh: tệp đính kèm, lệnh Memory/đọc nguyên văn, RAG hoặc chat thường."""
    with repo.connect() as db:
        repo.require_conversation(db, conversation_id)

    memory = MemoryRepository(repo)
    note = NOTE_COMMAND.fullmatch(question)
    wants_learn = FILE_COMMAND.fullmatch(question) is not None
    wants_read = READ_COMMAND.fullmatch(" ".join(normalized_words(question))) is not None

    if note and not note[1].strip():
        raise ValueError("Hãy viết nội dung muốn ghi nhớ sau lệnh.")
    if wants_learn and not (uploads or document_ids):
        raise ValueError("Chưa học được. Hãy đính kèm tài liệu cùng lệnh học.")
    if wants_read and not (uploads or document_ids):
        raise ValueError("Hãy đính kèm tệp cần đọc.")

    attachments = [read_attachment(repo, document_id, full_text=wants_read) for document_id in dict.fromkeys(document_ids)]
    for filename, content in uploads:
        stored = store_document(
            repo,
            filename,
            content,
            reuse=True,
            learn=not wants_learn,
            conversation_id=conversation_id,
        )
        attachment = read_attachment(repo, stored["id"], filename, full_text=wants_read)
        attachment["review_reason"] = stored["review_reason"] or attachment["review_reason"]
        if not any(
            item["document_id"] == attachment["document_id"] and item["filename"] == filename for item in attachments
        ):
            attachments.append(attachment)

    learned = []
    warnings = [f"{item['filename']} — {item['review_reason']}" for item in attachments if item["review_reason"]]
    trusted = [item for item in attachments if not item["review_reason"]]

    if wants_learn:
        learned = [
            document_memory_item(
                item["filename"],
                item["processing_key"],
                item["chunks"],
                item["embeddings"],
                item["review_reason"],
            )
            for item in attachments
        ]
    if note:
        body = note[1].strip()
        if not any(character.isalnum() for character in body):
            raise ValueError("Nội dung ghi nhớ cần có chữ hoặc số.")
        learned.append(memory_note_entry(f"Hội thoại #{conversation_id}", body))

    if mode == "auto":
        mode = resolve_auto_mode(memory, conversation_id, question, bool(attachments or wants_learn or learned or wants_read))

    cache_key, scope_key, cached_reply, revision, route = None, None, None, None, None
    documents: list[DocumentRead] = []

    if wants_learn or learned:
        reply = DocumentChatResponse(answer="\n".join(warnings))
    elif wants_read:
        documents = [
            DocumentRead(filename=item["filename"], sections=item["sections"], review_reason=item["review_reason"])
            for item in attachments
        ]
        reply = DocumentChatResponse(answer="")
    elif mode == "grounded" or attachments:
        route = "grounded"
        parts = evidence_questions(question)
        revision = memory.current_revision()
        signature = json.dumps(
            [mode, [(item["document_id"], item["revision"], item["filename"]) for item in attachments]],
            ensure_ascii=False,
        )
        cache_key = build_cache_key(question, signature, revision) if not warnings else None
        scope_key = build_scope_key(signature, revision) if (not warnings and len(parts) == 1) else None

        with memory_lock:
            memory.verify_revision(revision)
            cached_reply = get_cached_reply(cache_key)
            if cached_reply is None and scope_key is not None:
                cached_reply = get_semantic_cached_reply(parts[0], scope_key)
            if cached_reply is None:
                raw_sqlite = memory.cached(conversation_id, cache_key)
                if raw_sqlite:
                    cached_reply = DocumentChatResponse.model_validate_json(raw_sqlite)

            if cached_reply is not None:
                reply = cached_reply
            else:
                if mode == "grounded":
                    _, memory_rows, memory_vectors = memory.recall_all()
                else:
                    memory_rows, memory_vectors = [], np.empty((0, 0), dtype=np.float32)

                if len(parts) == 1:
                    reply = grounded_answer(parts[0], trusted, memory_rows, memory_vectors)
                else:
                    answers = [grounded_answer(part, trusted, memory_rows, memory_vectors) for part in parts]
                    reply = DocumentChatResponse(
                        answer="\n\n".join(answer.answer for answer in answers),
                        sources=[source for answer in answers for source in answer.sources],
                    )
                if warnings:
                    reply.answer += "\n\nTài liệu cần kiểm tra trước khi hỏi đáp.\n" + "\n".join(warnings)
    else:
        route = "normal"
        history = memory.conversation_history(conversation_id)
        reply = DocumentChatResponse(answer=generate_chat_reply(question, history=history))

    memory.save_turn(conversation_id, question, reply, attachments, revision, cache_key, learned, documents)
    if cache_key and cached_reply is None and not warnings:
        set_cached_reply(cache_key, reply)
        if scope_key and reply.answer != NO_EVIDENCE:
            set_semantic_cached_reply(scope_key, parts[0], reply)

    return SavedReply(
        answer=reply.answer,
        sources=reply.sources,
        attachments=attachments,
        cached=cached_reply is not None,
        read_documents=documents,
        route=route,
    )
