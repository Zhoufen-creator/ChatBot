import re
from decimal import Decimal

from app.models.chat import DocumentChatResponse, DocumentSource
from app.rag.text_utils import normalized_words
from app.services.document_comparison import operation_for, quantity_answer

SCOPE_LABELS = {"truong": "Cấp Trường", "khoa_vien": "Cấp Khoa/Viện"}
SCOPE_WORD = r"\s+(truong|khoa(?: vien)?|vien)\b"
SCOPE = re.compile(r"\b(?:cap|va|voi|khac|o|thuoc)" + SCOPE_WORD)
TITLE_SCOPE = re.compile(r"\bcap" + SCOPE_WORD)
ACADEMIC_SCORE = re.compile(
    r"^(?:diem (?:hoc tap trung binh|trung binh (?:hoc tap|nam hoc)|tong ket trung binh)|gpa)\b"
)
SCALED_NUMBER = re.compile(r"(?<!\d)(\d{1,3}(?:[.,]\d+)?)\s*/\s*(\d{1,3}(?:[.,]\d+)?)(?!\d)")
OTHER_SCORE = re.compile(r"\b(ngoai ngu|tieng anh|ren luyen|hoc phan|nghien cuu)\b")
STUDENT_AWARD = re.compile(r"\b(?:sv\s*5\s*t|sinh vien (?:5|nam) tot)\b")


def words(text: str) -> str:
    return " ".join(normalized_words(text))


def scopes_in(text: str, pattern: re.Pattern[str] = SCOPE) -> list[str]:
    return list(
        dict.fromkeys("truong" if match.group(1) == "truong" else "khoa_vien" for match in pattern.finditer(words(text)))
    )


def score_scopes(question: str) -> list[str]:
    text = words(question)
    if not re.search(r"\b(?:gpa|diem (?:hoc tap|trung binh|binh quan|tong ket))\b", text):
        return []
    if OTHER_SCORE.search(text):
        return []
    return scopes_in(question) or (list(SCOPE_LABELS) if re.search(r"\b(hai cap|ca hai cap)\b", text) else [])


def scope_for_source(source: dict) -> str | None:
    title = scopes_in(source["source"], TITLE_SCOPE)
    if len(title) == 1:
        return title[0]
    heading = scopes_in(source.get("heading") or "", TITLE_SCOPE)
    return heading[0] if len(heading) == 1 else None


def score_value(text: str, question: str) -> tuple[Decimal, Decimal] | None:
    normalized = words(text)
    if not ACADEMIC_SCORE.match(normalized):
        return None
    value = SCALED_NUMBER.search(text)
    if value is None or not re.search(r"\b(dat tu|toi thieu|it nhat)\b", words(text[: value.start()])):
        return None
    if OTHER_SCORE.search(words(text[: value.start()])):
        return None
    if re.search(r"\b(tich luy|toan khoa)\b", words(question)) and not re.search(
        r"\b(tich luy|toan khoa)\b", words(text[: value.start()])
    ):
        return None
    score, scale = (Decimal(number.replace(",", ".")) for number in value.groups())
    return (score, scale) if 0 <= score <= scale and scale > 0 else None


def answer_scoped_scores(question: str, scopes: list[str], rows: list[dict]) -> DocumentChatResponse:
    """Trích xuất và đối chiếu điểm học tập theo từng cấp từ dữ liệu nguồn đã xác minh."""
    found: dict[str, dict[tuple[Decimal, Decimal], DocumentSource]] = {scope: {} for scope in scopes}
    asks_student_award = STUDENT_AWARD.search(words(question))

    for row in rows:
        scope = scope_for_source(row)
        if scope not in found:
            continue
        if asks_student_award and not STUDENT_AWARD.search(words(f"{row['source']} {row.get('heading') or ''}")):
            continue
        lines = [line.strip() for line in row["text"].splitlines() if line.strip()] or [row["text"]]
        for line in lines:
            value = score_value(line, question)
            if value is not None:
                found[scope].setdefault(
                    value,
                    DocumentSource(
                        filename=row["source"],
                        excerpt=line,
                        page=row["page"],
                        memory_id=row.get("memory_id"),
                    ),
                )

    lines, sources, values = [], [], []
    for scope in scopes:
        label = SCOPE_LABELS[scope]
        matches = found[scope]
        if not matches:
            lines.append(f"{label}: Không đủ thông tin trong tài liệu.")
            continue
        if len(matches) != 1:
            lines.append(f"{label}: Các nguồn nêu mức điểm khác nhau. Chưa đủ căn cứ chọn một ngưỡng.")
            sources.extend(matches.values())
            continue
        (score, scale), source = next(iter(matches.items()))
        lines.append(f"{label}: tối thiểu {score}/{scale} ({source.filename}).")
        sources.append(source)
        values.append((score, scale))

    operation = operation_for(question)
    if len(scopes) == 2 and operation in {"difference", "sum", "average", "compare"}:
        computed = quantity_answer(operation, [(value, f"/{scale}") for value, scale in values])
        lines.append(computed or "Chưa đủ nguồn để tính.")
    return DocumentChatResponse(answer="\n\n".join(lines), sources=sources)
