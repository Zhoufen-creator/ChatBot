import re
from collections import Counter

import pymupdf

from app.readers.markitdown_reader import clean_markdown, convert_to_markdown
from app.readers.pdf_ocr import needs_ocr, ocr_candidates

SCALED_VALUE = re.compile(r"\b\d+(?:[.,]\d+)?\s*/\s*\d+(?:[.,]\d+)?\b")
DECIMAL_VALUE = re.compile(r"\b\d+[.,]\d+(?![\w.])")
MAX_OCR_PAGES = 12


def numbers(text: str, pattern: re.Pattern[str]) -> set[str]:
    return {re.sub(r"\s+", "", value.replace(",", ".")) for value in pattern.findall(text)}


def word_overlap(a: str, b: str) -> float:
    first = Counter(re.findall(r"[^\W\d_]+", a.casefold()))
    second = Counter(re.findall(r"[^\W\d_]+", b.casefold()))
    return sum((first & second).values()) / max(first.total(), second.total(), 1)


def markitdown_pages(content: bytes, page_count: int) -> list[str] | None:
    """Chuyển PDF sang Markdown bằng MarkItDown rồi tách theo ký tự ngắt trang (\\f) để giữ số trang.

    Trả về None nếu số trang không khớp với PyMuPDF (khi đó dùng PyMuPDF đọc từng trang).
    """
    try:
        parts = convert_to_markdown(content, ".pdf").split("\f")
    except ValueError:
        return None
    if len(parts) < page_count or any(part.strip() for part in parts[page_count:]):
        return None
    return [clean_markdown(part) for part in parts[:page_count]]


def page_text(page, text: str, method: str, can_ocr: bool) -> tuple[str, dict]:
    """Nhận văn bản trang từ MarkItDown; tự OCR khi trang là ảnh scan hoặc lớp chữ lỗi font, kèm cảnh báo."""
    report: dict = {"page": page.number + 1, "method": method, "tables": 0, "warning": None}
    has_image = any(
        pymupdf.Rect(image["bbox"]).get_area() >= page.rect.get_area() * 0.20 for image in page.get_image_info()
    )
    sparse_image = has_image and len(text.split()) < 35
    if not sparse_image and not needs_ocr(text):
        return text, report

    if not (text or page.get_image_info() or page.get_drawings()):
        report["method"] = "Trang trống"
        return "", report

    report["method"] = "Tesseract"
    if not can_ocr:
        report["warning"] = f"Đã vượt giới hạn OCR {MAX_OCR_PAGES} trang."
        return text, report
    try:
        first, second = ocr_candidates(page)
    except ValueError as error:
        report["warning"] = str(error)
        return text, report

    ocr_text, confidence = first
    if not ocr_text or (len(ocr_text.split()) < 0.84 * len(second[0].split()) and second[1] >= confidence - 6):
        ocr_text, confidence = second
    report.update(confidence=round(confidence, 1), layout_warning="OCR có thể sai dấu hoặc bố cục.")

    if confidence < 82 or word_overlap(first[0], second[0]) < 0.72:
        report["warning"] = "Kết quả OCR thiếu chữ hoặc hai cách phân vùng không thống nhất."
    elif (
        numbers(first[0], SCALED_VALUE) != numbers(second[0], SCALED_VALUE)
        or numbers(first[0], DECIMAL_VALUE) != numbers(second[0], DECIMAL_VALUE)
    ):
        report["warning"] = "Hai lượt OCR không thống nhất về số liệu. Cần đối chiếu bản gốc."
    elif not needs_ocr(text) and not numbers(text, SCALED_VALUE) <= numbers(ocr_text, SCALED_VALUE):
        report["warning"] = "OCR bỏ sót giá trị có trong lớp chữ của PDF."
    return ocr_text or text, report


def read_pdf(content: bytes, max_pages: int, max_chars: int) -> tuple[list[str], list[dict]]:
    """Đọc PDF theo từng trang (MarkItDown, OCR khi cần) và trả về văn bản trang cùng báo cáo chất lượng."""
    pages: list[str] = []
    report: list[dict] = []
    total, ocr_pages = 0, 0
    try:
        with pymupdf.open(stream=content, filetype="pdf") as pdf:
            if not pdf.is_pdf or pdf.needs_pass:
                raise ValueError("Tệp không phải PDF hợp lệ hoặc đang được bảo vệ bằng mật khẩu.")
            if len(pdf) > max_pages:
                raise ValueError(f"PDF vượt quá giới hạn {max_pages} trang.")
            converted = markitdown_pages(content, len(pdf))
            for page in pdf:
                if converted is not None:
                    raw, method = converted[page.number], "MarkItDown"
                else:
                    raw, method = page.get_text(sort=True).strip(), "PyMuPDF"
                text, entry = page_text(page, raw, method, ocr_pages < MAX_OCR_PAGES)
                ocr_pages += entry["method"] == "Tesseract"
                total += len(text)
                if total > max_chars:
                    raise ValueError(f"PDF vượt quá giới hạn {max_chars:,} ký tự.")
                pages.append(text)
                report.append(entry)
    except (pymupdf.FileDataError, RuntimeError) as error:
        raise ValueError("Không đọc được file PDF. Hãy kiểm tra lại file.") from error
    return pages, report
