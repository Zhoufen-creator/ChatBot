import re
import unicodedata
from pathlib import PurePosixPath

STOP_WORDS = set(
    "ai ay bao bi bo cac cai can cho co cua da dang dau day den duoc gi hay hon khac khi "
    "khong la lai lam luc moi mot nao nay nhung noi o phai ra roi sao se theo thi "
    "toi tren trong tu va ve vi voi vui long biet the nao nhu hay giup minh em ban "
    "what when where which how who is are the in at for to does do can me please".split()
)


def normalized_words(text: str) -> list[str]:
    """Tách từ đã hạ chữ thường và bỏ dấu tiếng Việt."""
    normalized = unicodedata.normalize("NFKD", text.casefold().replace("đ", "d"))
    plain_text = "".join(character for character in normalized if not unicodedata.combining(character))
    return re.findall(r"[^\W_]+", plain_text)


def search_terms(text: str) -> set[str]:
    """Trả về tập từ khóa nội dung sau khi loại bỏ stop words."""
    return set(normalized_words(text)) - STOP_WORDS


def is_summary_request(question: str) -> bool:
    """Nhận diện câu hỏi yêu cầu tóm tắt tài liệu."""
    return bool(re.search(r"\b(tom tat|summary|summari[sz]e)\b", " ".join(normalized_words(question))))


def document_title(filename: str) -> str:
    """Lấy tiêu đề hiển thị từ tên tệp gốc."""
    stem = PurePosixPath(filename).stem
    return re.sub(r"[_-]+", " ", stem).strip() or filename
