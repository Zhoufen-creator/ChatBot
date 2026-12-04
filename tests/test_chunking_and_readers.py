from io import BytesIO
from pathlib import Path

import pymupdf
import pytest
from docx import Document

from app.rag.chunking import (
    chunk_markdown,
    chunk_pdf_pages,
    chunk_plain_text,
    recursive_split,
    with_context,
)
from app.readers.document_reader import process_document
from app.readers.markitdown_reader import clean_markdown


def _build_docx(builder) -> bytes:
    doc = Document()
    builder(doc)
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _build_pdf(pages_lines: list[list[str]]) -> bytes:
    pdf = pymupdf.open()
    for lines in pages_lines:
        page = pdf.new_page()
        y = 72
        for line in lines:
            page.insert_text((72, y), line, fontsize=11)
            y += 18
    return pdf.tobytes()


def test_recursive_split_respects_max_chars():
    text = ("Đây là một đoạn văn bản dài để kiểm tra việc chia đoạn đệ quy. " * 25).strip()
    parts = recursive_split(text, max_chars=200, overlap=30)
    assert len(parts) > 1
    assert all(len(part) <= 200 for part in parts)


def test_chunk_markdown_preserves_hierarchy_and_ignores_code_comments():
    md = (
        "# Quy chế phòng máy\n\n"
        "## Giờ mở cửa\n\n"
        "Mở cửa từ 07:30 đến 17:00.\n\n"
        "```python\n"
        "# Không phải tiêu đề Markdown\n"
        "print('ok')\n"
        "```\n\n"
        "## Liên hệ\n\n"
        "Số nội bộ 305.\n"
    )
    chunks = chunk_markdown(md, "phong may", max_chars=300)
    assert len(chunks) == 2
    assert chunks[0].context == "phong may - Quy chế phòng máy > Giờ mở cửa"
    assert "# Không phải tiêu đề Markdown" in chunks[0].text
    assert chunks[1].context == "phong may - Quy chế phòng máy > Liên hệ"
    assert with_context(chunks[1].context, chunks[1].text).startswith("phong may - Quy chế phòng máy > Liên hệ\n")


def test_chunk_pdf_pages_carries_heading_across_pages():
    pages = [
        "1. Quy định chung\nSinh viên phải mang thẻ khi vào phòng máy.",
        "Nội dung tiếp theo của quy định ở trang hai.\n2. Xử lý sự cố\nGọi số 305.",
    ]
    chunks = chunk_pdf_pages(pages, "noi quy", max_chars=500)
    assert [chunk.page for chunk in chunks] == [1, 2, 2]
    assert chunks[0].context == "noi quy - 1. Quy định chung"
    assert chunks[1].context == "noi quy - 1. Quy định chung"
    assert chunks[2].context == "noi quy - 2. Xử lý sự cố"


def test_docx_converted_to_markdown_and_chunked():
    def build(doc: Document):
        doc.add_heading("Quy định sử dụng", level=1)
        doc.add_heading("Thời gian", level=2)
        doc.add_paragraph("Mở cửa từ thứ Hai đến thứ Sáu.")
        doc.add_paragraph("Mang thẻ sinh viên", style="List Number")
        table = doc.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "Phòng"
        table.cell(0, 1).text = "Số máy"
        table.cell(1, 0).text = "A305"
        table.cell(1, 1).text = "36"

    doc = process_document("huong dan.docx", _build_docx(build))
    assert doc.text.startswith("# Quy định sử dụng\n\n## Thời gian")
    assert "1. Mang thẻ sinh viên" in doc.text
    assert "| Phòng | Số máy |\n| --- | --- |\n| A305 | 36 |" in doc.text  # hàng tiêu đề rỗng đã được bỏ
    assert len(doc.chunks) == 1
    assert doc.chunks[0].context == "huong dan - Quy định sử dụng > Thời gian"


def test_clean_markdown_drops_embedded_images():
    md = "Trước ảnh\n\n![](data:image/png;base64...)\n\n\n\nSau ảnh"
    assert clean_markdown(md) == "Trước ảnh\n\nSau ảnh"


def test_clean_markdown_normalizes_spaces_and_unicode():
    decomposed = "Thông tin phòng"  # NFD + NBSP như PDF hay xuất ra
    assert clean_markdown(decomposed) == "Thông tin phòng"


def test_process_document_for_md_docx_and_pdf():
    demo_md = Path(__file__).resolve().parents[1] / "demo" / "phong-may.md"
    md_doc = process_document("phong-may.md", demo_md.read_bytes())
    assert len(md_doc.chunks) >= 1
    assert "Phòng máy tính" in md_doc.chunks[0].context

    pdf_bytes = _build_pdf([["1. Thong tin phong may", "Phong A305 co 36 may tinh."], ["2. Lien he", "So noi bo 305."]])
    pdf_doc = process_document("phong-may.pdf", pdf_bytes)
    assert pdf_doc.pages is not None and len(pdf_doc.pages) == 2
    assert pdf_doc.chunks[0].page == 1
    assert pdf_doc.chunks[-1].page == 2

    docx_bytes = _build_docx(lambda doc: doc.add_paragraph("Nội dung thử nghiệm Word."))
    word_doc = process_document("thu.docx", docx_bytes)
    assert word_doc.pages is None
    assert "Nội dung thử nghiệm Word." in word_doc.text


def test_process_document_validation_errors():
    with pytest.raises(ValueError):
        process_document("notes.txt", b"hello")
    with pytest.raises(ValueError):
        process_document("bad.md", b"\xff\xfe\x00")
    with pytest.raises(ValueError):
        process_document("empty.md", b"   \n  ")
    with pytest.raises(ValueError):
        process_document("bad.docx", b"not-a-zip")
    assert chunk_plain_text("Ghi chú ngắn", "Hội thoại #1")[0].context == "Hội thoại #1"
