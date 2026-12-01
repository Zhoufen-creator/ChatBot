import re
from dataclasses import dataclass

from app.config import CHUNK_MAX_CHARS, CHUNK_OVERLAP_CHARS

SEPARATORS = ["\n\n", "\n", ". ", "; ", " "]

WIKI_HEADING_RE = re.compile(r"^=+\s*(.+?)\s*=+$")
MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
FENCE_RE = re.compile(r"^(```|~~~)")
NUMBERED_HEADING_RE = re.compile(
    r"^(?:(?:Phần|Chương|Mục|Điều)\s+[IVX\d]+(?:\.\d+)*|[IVX]+\.|\d+(?:\.\d+)*\.?)\s+[^\d\s].*$"
)


@dataclass(frozen=True)
class DocumentChunk:
    """Một đoạn văn bản đã chia kèm ngữ cảnh tiêu đề và số trang (nếu có)."""

    text: str
    page: int | None = None
    context: str = ""


def with_context(context: str, text: str) -> str:
    """Ghép ngữ cảnh vào trước nội dung đoạn để embedding và prompt hiểu chủ đề."""
    return f"{context}\n{text}" if context else text


def format_context(title: str, headings: list[str]) -> str:
    clean = [item.strip() for item in headings if item and item.strip()]
    if not clean:
        return title
    return f"{title} - {' > '.join(clean)}" if title else " > ".join(clean)


def _apply_overlap(chunks: list[str], overlap: int, max_chars: int) -> list[str]:
    if overlap <= 0 or len(chunks) <= 1:
        return chunks
    merged = [chunks[0]]
    for prev, curr in zip(chunks, chunks[1:]):
        tail = prev[-overlap:].lstrip()
        space_index = tail.find(" ")
        if 0 <= space_index < len(tail) - 1:
            tail = tail[space_index + 1 :].strip()
        if tail and len(tail) + 1 + len(curr) <= max_chars and not curr.startswith(tail):
            merged.append(f"{tail}\n{curr}")
        else:
            merged.append(curr)
    return merged


def recursive_split(
    text: str,
    max_chars: int = CHUNK_MAX_CHARS,
    overlap: int = CHUNK_OVERLAP_CHARS,
    separators: list[str] | None = None,
) -> list[str]:
    """Chia văn bản theo thứ tự ưu tiên phân tách tự nhiên, giới hạn tối đa max_chars."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    active_separators = SEPARATORS if separators is None else separators
    if not active_separators:
        step = max(1, max_chars - min(overlap, max_chars // 2))
        return [cleaned[i : i + max_chars].strip() for i in range(0, len(cleaned), step) if cleaned[i : i + max_chars].strip()]

    sep, rest = active_separators[0], active_separators[1:]
    chunks: list[str] = []
    current = ""
    oversized_splits = False

    for part in cleaned.split(sep):
        part = part.strip() if sep in {"\n\n", "\n"} else part
        if not part:
            continue
        candidate = f"{current}{sep}{part}" if current else part
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            chunks.append(current.strip())
        if len(part) > max_chars:
            oversized_splits = True
            chunks.extend(recursive_split(part, max_chars, overlap, rest))
            current = ""
        else:
            current = part
    if current:
        chunks.append(current.strip())

    # Chỉ chèn overlap khi một khối dài bị xẻ nhỏ ở mức câu/từ để giữ mạch câu mà không lặp đoạn rời.
    if oversized_splits and sep not in {"\n\n", "\n"}:
        return _apply_overlap(chunks, overlap, max_chars)
    return chunks


def _is_pdf_heading(line: str) -> bool:
    if not line or len(line) > 110 or "|" in line or line.startswith(("-", "+", "*", "•", "–", "—")):
        return False
    if NUMBERED_HEADING_RE.match(line):
        # Tránh nhận nhầm câu văn dài có số thứ tự đầu dòng thành tiêu đề.
        return not (line.endswith(".") and len(line.split()) > 12)
    letters = [ch for ch in line if ch.isalpha()]
    return 4 <= len(letters) <= 75 and line == line.upper()


def _push_heading(stack: list[tuple[int, str]], level: int, heading: str) -> list[tuple[int, str]]:
    trimmed = [(lvl, name) for lvl, name in stack if lvl < level]
    trimmed.append((level, heading.strip()))
    return trimmed


def _split_markdown_sections(text: str) -> list[tuple[list[str], str]]:
    sections: list[tuple[list[str], str]] = []
    stack: list[tuple[int, str]] = []
    buffer: list[str] = []
    in_fence = False

    for raw_line in text.replace("\r\n", "\n").replace("\r", "\n").splitlines():
        stripped = raw_line.strip()
        if FENCE_RE.match(stripped):
            in_fence = not in_fence
            buffer.append(raw_line)
            continue

        if not in_fence:
            md_match = MD_HEADING_RE.match(stripped)
            wiki_match = WIKI_HEADING_RE.match(stripped) if md_match is None else None
            if md_match or wiki_match:
                body = "\n".join(buffer).strip()
                if body:
                    sections.append(([name for _, name in stack], body))
                buffer = []
                if md_match:
                    stack = _push_heading(stack, len(md_match.group(1)), md_match.group(2))
                else:
                    stack = _push_heading(stack, 1, wiki_match.group(1))
                continue
        buffer.append(raw_line)

    body = "\n".join(buffer).strip()
    if body:
        sections.append(([name for _, name in stack], body))
    return sections


def chunk_markdown(
    text: str,
    title: str,
    max_chars: int = CHUNK_MAX_CHARS,
    overlap: int = CHUNK_OVERLAP_CHARS,
) -> list[DocumentChunk]:
    """Chia tài liệu Markdown theo cấu trúc tiêu đề (#..######) kết hợp recursive split."""
    chunks: list[DocumentChunk] = []
    for headings, body in _split_markdown_sections(text):
        context = format_context(title, headings)
        for piece in recursive_split(body, max_chars=max_chars, overlap=overlap):
            chunks.append(DocumentChunk(text=piece, page=None, context=context))
    return chunks


def chunk_word_blocks(
    blocks: list[tuple[int, str]],
    title: str,
    max_chars: int = CHUNK_MAX_CHARS,
    overlap: int = CHUNK_OVERLAP_CHARS,
) -> list[DocumentChunk]:
    """Chia tài liệu Word dựa trên cấp tiêu đề (Heading styles hoặc đánh số) và recursive split."""
    sections: list[tuple[list[str], str]] = []
    stack: list[tuple[int, str]] = []
    buffer: list[str] = []

    for level, text in blocks:
        stripped = text.strip()
        if not stripped:
            continue
        effective_level = level
        if effective_level == 0 and _is_pdf_heading(stripped):
            effective_level = (stack[-1][0] + 1) if stack else 1
        if effective_level > 0:
            body = "\n\n".join(buffer).strip()
            if body:
                sections.append(([name for _, name in stack], body))
            buffer = []
            stack = _push_heading(stack, effective_level, stripped)
        else:
            buffer.append(stripped)

    body = "\n\n".join(buffer).strip()
    if body:
        sections.append(([name for _, name in stack], body))

    chunks: list[DocumentChunk] = []
    for headings, section_body in sections:
        context = format_context(title, headings)
        for piece in recursive_split(section_body, max_chars=max_chars, overlap=overlap):
            chunks.append(DocumentChunk(text=piece, page=None, context=context))
    return chunks


def chunk_pdf_pages(
    pages: list[str],
    title: str,
    max_chars: int = CHUNK_MAX_CHARS,
    overlap: int = CHUNK_OVERLAP_CHARS,
) -> list[DocumentChunk]:
    """Chia từng trang PDF theo ngữ cảnh tiêu đề xuyên trang và recursive split."""
    chunks: list[DocumentChunk] = []
    active_heading = ""

    for page_number, page_text in enumerate(pages, start=1):
        blocks: list[tuple[str, str]] = []
        lines: list[str] = []
        for raw_line in page_text.splitlines():
            line = raw_line.strip()
            if _is_pdf_heading(line):
                body = "\n".join(lines).strip()
                if body:
                    blocks.append((active_heading, body))
                active_heading = line
                lines = [line]
            else:
                lines.append(raw_line)
        body = "\n".join(lines).strip()
        if body:
            blocks.append((active_heading, body))

        for heading, section_body in blocks:
            context = format_context(title, [heading] if heading else [])
            for piece in recursive_split(section_body, max_chars=max_chars, overlap=overlap):
                chunks.append(DocumentChunk(text=piece, page=page_number, context=context))
    return chunks


def chunk_plain_text(
    text: str,
    title: str,
    max_chars: int = CHUNK_MAX_CHARS,
    overlap: int = CHUNK_OVERLAP_CHARS,
) -> list[DocumentChunk]:
    """Chia văn bản thuần (ghi chú hội thoại hoặc fallback) bằng recursive split."""
    return [
        DocumentChunk(text=piece, page=None, context=title)
        for piece in recursive_split(text, max_chars=max_chars, overlap=overlap)
    ]
