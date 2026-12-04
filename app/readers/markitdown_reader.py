"""Chuyển PDF/DOCX sang Markdown bằng Microsoft MarkItDown để dùng chung luồng chia đoạn Markdown của RAG."""

import re
import unicodedata
from functools import lru_cache
from io import BytesIO
from zipfile import is_zipfile

from markitdown import MarkItDown, MarkItDownException, StreamInfo

DATA_URI_IMAGE = re.compile(r"!\[[^\]]*\]\(data:[^)]*\)")
EMPTY_TABLE_ROW = re.compile(r"^\|(?:\s*\|)+\s*$")
UNICODE_SPACES = re.compile(r"[\u00a0\u2000-\u200a\u202f\u205f\u3000]")
TABLE_SEPARATOR = re.compile(r"^\|(?:\s*:?-{3,}:?\s*\|)+\s*$")


@lru_cache(maxsize=1)
def _converter() -> MarkItDown:
    return MarkItDown(enable_plugins=False)


def _promote_table_headers(markdown: str) -> str:
    """Bảng Word không có hàng tiêu đề được MarkItDown xuất kèm một hàng rỗng; đưa hàng dữ liệu đầu lên làm tiêu đề."""
    lines = markdown.split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        if (
            i + 2 < len(lines)
            and EMPTY_TABLE_ROW.match(lines[i].strip())
            and TABLE_SEPARATOR.match(lines[i + 1].strip())
            and lines[i + 2].strip().startswith("|")
        ):
            out.extend([lines[i + 2], lines[i + 1]])
            i += 3
            continue
        out.append(lines[i])
        i += 1
    return "\n".join(out)


def clean_markdown(markdown: str) -> str:
    """Chuẩn hóa Unicode/khoảng trắng (PDF hay xuất NBSP), bỏ ảnh nhúng, sửa hàng tiêu đề bảng rỗng, dồn dòng trống."""
    text = UNICODE_SPACES.sub(" ", unicodedata.normalize("NFC", markdown))
    text = DATA_URI_IMAGE.sub("", text)
    text = _promote_table_headers(text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def convert_to_markdown(content: bytes, extension: str) -> str:
    """Chuyển nội dung tệp (.pdf hoặc .docx) sang Markdown; lỗi chuyển đổi được báo bằng ValueError."""
    if extension == ".docx" and not is_zipfile(BytesIO(content)):
        raise ValueError("File .docx bị hỏng hoặc không đúng định dạng Word.")
    try:
        result = _converter().convert_stream(BytesIO(content), stream_info=StreamInfo(extension=extension))
    except MarkItDownException as error:
        raise ValueError(f"Không chuyển được tệp {extension} sang Markdown. Hãy kiểm tra lại file.") from error
    return result.markdown or ""
