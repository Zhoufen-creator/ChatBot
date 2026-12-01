import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import PurePosixPath

import numpy as np

from app.config import (
    CHUNK_MAX_CHARS,
    CHUNK_OVERLAP_CHARS,
    EMBEDDING_MODEL,
    GROQ_MODEL,
    RETRIEVAL_VERSION,
    TOP_K_MULTI,
    TOP_K_SINGLE,
)
from app.rag.chunking import DocumentChunk, with_context
from app.rag.embedding import decode_matrix, embed_passages, encode_matrix
from app.readers.document_reader import DOCUMENT_EXTENSIONS, extraction_version, process_document
from app.repositories.chat_repository import ChatRepository
from app.repositories.memory_repository import MemoryRepository


def _embed_chunks(chunks: list[DocumentChunk]) -> np.ndarray:
    if not chunks:
        return np.empty((0, 0), dtype=np.float32)
    return embed_passages([with_context(chunk.context, chunk.text) for chunk in chunks])


def prepare_document(filename: str, content: bytes) -> dict:
    """Trích xuất nội dung, chia đoạn và tính embedding E5 (nếu tài liệu đạt kiểm tra)."""
    extension = PurePosixPath(filename).suffix.lower()
    content_hash = sha256(content).hexdigest()
    document = process_document(filename, content)
    has_warning = bool(document.report and any(page["warning"] for page in document.report))
    vectors = _embed_chunks(document.chunks) if not has_warning else np.empty((0, 0), dtype=np.float32)

    return {
        "processing_key": f"{extraction_version(extension)}:{extension}:{content_hash}",
        "content_sha256": content_hash,
        "extracted_text": document.text,
        "chunks_json": json.dumps([asdict(chunk) for chunk in document.chunks], ensure_ascii=False),
        "pages_json": json.dumps(document.pages, ensure_ascii=False) if document.pages is not None else None,
        "report_json": json.dumps(document.report, ensure_ascii=False) if document.report is not None else None,
        "embeddings_blob": encode_matrix(vectors) if vectors.size > 0 else None,
    }


def extraction_warning(processed) -> str | None:
    """Trả về thông báo cảnh báo chất lượng đọc PDF nếu có trang lỗi hoặc thiếu OCR."""
    warnings = [
        f"Trang {page['page']} — {page['warning']}"
        for page in json.loads(processed["report_json"] or "[]")
        if page["warning"]
    ]
    if processed["report_json"] is None and ":.pdf:" in processed["processing_key"]:
        return "PDF cũ chưa có kiểm tra theo trang. Hãy xử lý lại trong Memory."
    return "\n".join(warnings) or None


def store_document(
    repo: ChatRepository,
    filename: str,
    content: bytes,
    *,
    reuse: bool = False,
    learn: bool = True,
    conversation_id: int | None = None,
) -> dict:
    """Lưu tệp tải lên, tái sử dụng dữ liệu xử lý và tự động nạp vào Memory khi được bật."""
    extension = PurePosixPath(filename).suffix.lower()
    if extension not in DOCUMENT_EXTENSIONS:
        raise ValueError("Vui lòng chọn file .md, .pdf, .doc hoặc .docx.")

    processing_key = f"{extraction_version(extension)}:{extension}:{sha256(content).hexdigest()}"
    existing = repo.get_processed_document(processing_key)
    processed = dict(existing) if existing is not None else prepare_document(filename, content)
    warning = extraction_warning(processed) or (
        MemoryRepository(repo).document_review(processing_key) if existing else None
    )

    chunks = [DocumentChunk(**chunk) for chunk in json.loads(processed["chunks_json"])]
    vectors = decode_matrix(processed.get("embeddings_blob"), len(chunks))
    if not warning and chunks and vectors.size == 0:
        vectors = _embed_chunks(chunks)
        processed["embeddings_blob"] = encode_matrix(vectors)
        with repo.connect(write=True) as db:
            db.execute(
                "UPDATE document_texts SET embeddings_blob = ? WHERE processing_key = ?",
                (processed["embeddings_blob"], processing_key),
            )

    stored = repo.save_document(
        filename,
        extension,
        content,
        processed,
        reuse=reuse,
        needs_review=bool(warning),
    )
    stored["review_reason"] = warning
    if learn:
        item = document_memory_item(stored["filename"], stored["processing_key"], chunks, vectors, warning)
        stored["memory_id"] = MemoryRepository(repo).learn_upload(item, conversation_id)
    return stored


def document_memory_item(
    source: str,
    processing_key: str,
    chunks: list[DocumentChunk],
    vectors: np.ndarray,
    review_reason: str | None = None,
) -> dict:
    """Tạo bản ghi Memory từ tài liệu kèm vector E5 tương ứng từng chunk."""
    identity = processing_key.split(":", 1)[1]
    paired = (
        [(chunk, vectors[index]) for index, chunk in enumerate(chunks)]
        if not review_reason and vectors.size > 0
        else []
    )
    return {
        "source": source,
        "kind": "document",
        "fingerprint": sha256(f"document:{identity}".encode()).hexdigest(),
        "processing_key": processing_key,
        "review_reason": review_reason,
        "chunks": paired,
    }


def answer_cache_key(question: str, signature: str, revision: int) -> str:
    """Sinh khóa cache phụ thuộc vào câu hỏi, tập tệp, phiên bản Memory và cấu hình RAG."""
    settings = {
        "question": question,
        "content": signature,
        "revision": revision,
        "model": GROQ_MODEL,
        "embedding_model": EMBEDDING_MODEL,
        "retrieval": RETRIEVAL_VERSION,
        "chunk_max_chars": CHUNK_MAX_CHARS,
        "chunk_overlap_chars": CHUNK_OVERLAP_CHARS,
        "top_k_single": TOP_K_SINGLE,
        "top_k_multi": TOP_K_MULTI,
    }
    return sha256(json.dumps(settings, sort_keys=True).encode("utf-8")).hexdigest()
