from dataclasses import dataclass
from pathlib import PurePosixPath

from app.config import (
    EXTRACTION_VERSION,
    MAX_PDF_PAGES,
    MAX_TEXT_CHARS,
    PDF_EXTRACTION_VERSION,
)
from app.rag.chunking import (
    DocumentChunk,
    chunk_markdown,
    chunk_pdf_pages,
    chunk_word_blocks,
)
from app.rag.text_utils import document_title
from app.readers.pdf_reader import read_pdf
from app.readers.word_reader import read_docx_blocks, read_legacy_doc_blocks

DOCUMENT_EXTENSIONS = {".md", ".pdf", ".doc", ".docx"}


@dataclass(frozen=True)
class ProcessedDocument:
    """Kết quả trích xuất văn bản và chia đoạn từ tệp tải lên."""

    text: str
    chunks: list[DocumentChunk]
    pages: list[str] | None = None
    report: list[dict] | None = None


def extraction_version(extension: str) -> str:
    """Trả về mã phiên bản bộ đọc để phân biệt cache khi nâng cấp parser/chunker."""
    return PDF_EXTRACTION_VERSION if extension == ".pdf" else EXTRACTION_VERSION


def read_markdown(content: bytes) -> str:
    """Giải mã Markdown UTF-8 và từ chối tệp nhị phân."""
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("File Markdown phải dùng mã hóa UTF-8.") from error
    if "\x00" in text:
        raise ValueError("File Markdown phải là văn bản UTF-8.")
    return text


def process_document(filename: str, content: bytes) -> ProcessedDocument:
    """Đọc tệp .md, .pdf, .doc hoặc .docx và chia đoạn theo cấu trúc recursive + context."""
    extension = PurePosixPath(filename).suffix.lower()
    if extension not in DOCUMENT_EXTENSIONS:
        raise ValueError("Vui lòng chọn file .md, .pdf, .doc hoặc .docx.")

    title = document_title(filename)
    pages: list[str] | None = None
    report: list[dict] | None = None

    if extension == ".pdf":
        pages, report = read_pdf(content, MAX_PDF_PAGES, MAX_TEXT_CHARS)
        text = "\n\n".join(pages)
        chunks = chunk_pdf_pages(pages, title)
    elif extension == ".md":
        text = read_markdown(content)
        if len(text) > MAX_TEXT_CHARS:
            raise ValueError("Tài liệu vượt quá 250.000 ký tự.")
        chunks = chunk_markdown(text, title)
    else:
        blocks = read_docx_blocks(content) if extension == ".docx" else read_legacy_doc_blocks(content)
        text = "\n\n".join(block_text for _, block_text in blocks)
        if len(text) > MAX_TEXT_CHARS:
            raise ValueError("Tài liệu vượt quá 250.000 ký tự.")
        chunks = chunk_word_blocks(blocks, title)

    if not text.strip() and not (report and any(page["warning"] for page in report)):
        if extension == ".pdf":
            raise ValueError("PDF không có nội dung văn bản hoặc hình ảnh để đọc.")
        raise ValueError("Tài liệu không có nội dung văn bản.")
    return ProcessedDocument(text=text, chunks=chunks, pages=pages, report=report)
