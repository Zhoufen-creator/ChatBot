import numpy as np

from app.config import TOP_K_MULTI, TOP_K_SINGLE
from app.models.chat import DocumentSource
from app.rag.chunking import DocumentChunk
from app.rag.embedding import embed_query
from app.rag.text_utils import is_summary_request


def cosine_similarities(vectors: np.ndarray, query_vec: np.ndarray) -> np.ndarray:
    """Tính cosine similarity giữa ma trận đoạn văn bản đã chuẩn hóa L2 và vector truy vấn."""
    if vectors.size == 0:
        return np.empty((0,), dtype=np.float32)
    return vectors @ query_vec


def retrieve_top_k(
    query_vec: np.ndarray,
    records: list[dict],
    vectors: np.ndarray,
    top_k: int,
) -> list[dict]:
    """Xếp hạng và trả về top_k bản ghi theo điểm cosine similarity giảm dần."""
    if not records or vectors.size == 0:
        return []
    scores = cosine_similarities(vectors, query_vec)
    limit = min(top_k, len(records))
    top_indices = np.argsort(scores)[::-1][:limit]
    return [{**records[int(idx)], "score": float(scores[int(idx)])} for idx in top_indices]


def sample_summary_sources(attachments: list[dict], limit: int = TOP_K_MULTI) -> list[DocumentSource]:
    """Lấy mẫu rải đều xuyên suốt tài liệu đính kèm khi người dùng yêu cầu tóm tắt."""
    non_empty = [item for item in attachments if item.get("chunks")]
    if not non_empty:
        return []
    per_file = max(1, limit // len(non_empty))
    sources: list[DocumentSource] = []
    seen: set[tuple[str, int | None, str]] = set()
    for item in non_empty:
        chunks: list[DocumentChunk] = item["chunks"]
        slots = min(per_file, len(chunks))
        for slot in range(slots):
            chunk = chunks[(2 * slot + 1) * len(chunks) // (2 * slots)]
            key = (item["filename"], chunk.page, chunk.text)
            if key in seen:
                continue
            seen.add(key)
            sources.append(
                DocumentSource(
                    filename=item["filename"],
                    excerpt=chunk.text,
                    page=chunk.page,
                    context=chunk.context,
                )
            )
    return sources[:limit]


def retrieve_sources(
    question: str,
    attachments: list[dict],
    memory_rows: list[dict],
    memory_vectors: np.ndarray,
    query_vec: np.ndarray | None = None,
) -> list[DocumentSource]:
    """Truy xuất ngữ cảnh phù hợp nhất bằng E5 cosine similarity từ tệp đính kèm và Memory."""
    if attachments and is_summary_request(question):
        return sample_summary_sources(attachments)

    q_vec = embed_query(question) if query_vec is None else query_vec
    candidates: list[dict] = []
    matrices: list[np.ndarray] = []

    for item in attachments:
        chunks: list[DocumentChunk] = item.get("chunks") or []
        vectors: np.ndarray | None = item.get("embeddings")
        if not chunks or vectors is None or vectors.size == 0:
            continue
        for chunk in chunks:
            candidates.append(
                {
                    "filename": item["filename"],
                    "excerpt": chunk.text,
                    "page": chunk.page,
                    "memory_id": item.get("memory_id"),
                    "context": chunk.context,
                }
            )
        matrices.append(vectors)

    if memory_rows and memory_vectors.size > 0:
        for row in memory_rows:
            candidates.append(
                {
                    "filename": row["source"],
                    "excerpt": row["text"],
                    "page": row["page"],
                    "memory_id": row["memory_id"],
                    "context": row["context"],
                }
            )
        matrices.append(memory_vectors)

    if not candidates or not matrices:
        return []

    combined_matrix = matrices[0] if len(matrices) == 1 else np.vstack(matrices)
    scores = cosine_similarities(combined_matrix, q_vec)
    ranked_indices = np.argsort(scores)[::-1]

    distinct_sources = {
        (item["memory_id"], item["filename"]) for item in candidates
    }
    limit = TOP_K_MULTI if len(distinct_sources) > 1 else TOP_K_SINGLE

    selected: list[DocumentSource] = []
    seen_chunks: set[tuple[str, int | None, str]] = set()
    for idx in ranked_indices:
        item = candidates[int(idx)]
        dedup_key = (item["filename"], item["page"], item["excerpt"])
        if dedup_key in seen_chunks:
            continue
        seen_chunks.add(dedup_key)
        selected.append(
            DocumentSource(
                filename=item["filename"],
                excerpt=item["excerpt"],
                page=item["page"],
                memory_id=item["memory_id"],
                context=item["context"],
                score=float(scores[int(idx)]),
            )
        )
        if len(selected) >= limit:
            break
    return selected
