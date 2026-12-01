import os
import re
import shutil
import subprocess
from csv import QUOTE_NONE, DictReader
from io import StringIO
from math import sqrt
from pathlib import Path

import pymupdf


def needs_ocr(text: str) -> bool:
    """Phát hiện trang PDF không có lớp chữ hoặc bị lỗi mã hóa font."""
    words = text.split()
    broken = re.findall(r"\w[~<>?{};\\]+\w|\ufffd|\(cid:\d+\)|[\ue000-\uf8ff]|Ã[\x80-\xbf]|á[º»]", text)
    return not any(character.isalnum() for character in text) or len(broken) >= max(3, len(words) / 40)


def ocr_candidates(page) -> list[tuple[str, float]]:
    """Chạy Tesseract OCR theo 2 chế độ phân vùng (PSM 3 và PSM 6) để đối chiếu."""
    configured = os.environ.get("TESSERACT_PATH")
    candidates = [
        configured or shutil.which("tesseract"),
        Path(__file__).resolve().parents[2] / ".venv" / "ocr" / "tesseract.exe",
        Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Tesseract-OCR" / "tesseract.exe",
    ]
    executable = next((Path(path) for path in candidates if path and Path(path).is_file()), None)
    if executable is None:
        raise ValueError("Trang PDF có lớp chữ lỗi hoặc là ảnh scan. Cần Tesseract OCR và dữ liệu tiếng Việt (vie).")

    area = page.rect.width * page.rect.height
    dpi = min(300, int(72 * sqrt(10_000_000 / max(area, 1))))
    if dpi < 85:
        raise ValueError("Kích thước trang PDF quá lớn để OCR an toàn. Hãy thu nhỏ trang trước.")

    image = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY).tobytes("png")
    results: list[tuple[str, float]] = []
    for segmentation in ("3", "6"):
        try:
            result = subprocess.run(
                [str(executable), "stdin", "stdout", "-l", "vie+eng", "--dpi", str(dpi), "--psm", segmentation, "tsv"],
                input=image,
                capture_output=True,
                check=True,
                timeout=35,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.SubprocessError) as error:
            raise ValueError("Không OCR được trang PDF. Kiểm tra Tesseract và các gói vie, eng rồi xử lý lại.") from error
        results.append(read_ocr_tsv(result.stdout.decode("utf-8")))
    return results


def read_ocr_tsv(output: str) -> tuple[str, float]:
    """Ghép TSV đầu ra của Tesseract thành văn bản giữ nguyên ngắt đoạn và độ tin cậy trung bình."""
    lines: dict[tuple[str, str, str], list[str]] = {}
    confidence: list[float] = []
    for row in DictReader(StringIO(output), delimiter="\t", quoting=QUOTE_NONE):
        if row["level"] != "5" or not row["text"] or not row["text"].strip():
            continue
        key = (row["block_num"], row["par_num"], row["line_num"])
        lines.setdefault(key, []).append(row["text"])
        confidence.append(float(row["conf"]))

    text: list[str] = []
    previous = None
    for key, words in lines.items():
        if previous is not None and previous[:2] != key[:2]:
            text.append("")
        text.append(" ".join(words))
        previous = key
    return "\n".join(text), sum(confidence) / len(confidence) if confidence else 0.0
