from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from app.config import MAX_FILES, MAX_UPLOAD_BYTES
from app.models.chat import Conversation, ConversationDetail, CreateConversation, RenameConversation, SavedReply
from app.rag.generation import LLMError
from app.repositories.chat_repository import ChatRepository, RepositoryError
from app.repositories.memory_repository import MemoryRepository
from app.services.memory_service import reprocess_memory, send_turn
from app.services.storage_service import store_document

VIEWS_DIR = Path(__file__).resolve().parents[1] / "views"
STATIC_DIR = VIEWS_DIR / "static"

router = APIRouter()


def get_repository(request: Request) -> ChatRepository:
    return request.app.state.repository


Repository = Annotated[ChatRepository, Depends(get_repository)]


def read_upload(document: UploadFile) -> tuple[str, bytes]:
    """Đọc tệp tải lên và kiểm tra tên tệp hợp lệ cùng giới hạn 5 MB."""
    filename = (document.filename or "").replace("\\", "/").rsplit("/", maxsplit=1)[-1].strip()
    if not filename or len(filename) > 255 or any(ord(character) < 32 for character in filename):
        raise HTTPException(status_code=400, detail="Tên tài liệu không hợp lệ.")
    content = document.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Tài liệu vượt quá giới hạn 5 MB.")
    return filename, content


@router.get("/", response_class=HTMLResponse, include_in_schema=False)
def show_chat_page() -> HTMLResponse:
    html = (VIEWS_DIR / "index.html").read_text(encoding="utf-8")
    for asset, marker in (("chat.css", "__CSS_VERSION__"), ("chat.js", "__JS_VERSION__")):
        version = sha256((STATIC_DIR / asset).read_bytes()).hexdigest()[:12]
        html = html.replace(marker, version)
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})


@router.get("/api/conversations", response_model=list[Conversation])
def list_conversations(repo: Repository) -> list[dict]:
    return repo.list_conversations()


@router.post("/api/conversations", response_model=Conversation, status_code=201)
def new_conversation(payload: CreateConversation, repo: Repository) -> dict:
    return repo.create_conversation(payload.title)


@router.get("/api/conversations/{conversation_id}", response_model=ConversationDetail)
def conversation_detail(conversation_id: int, repo: Repository) -> dict:
    return repo.get_conversation(conversation_id)


@router.patch("/api/conversations/{conversation_id}", response_model=Conversation)
def rename_conversation(conversation_id: int, payload: RenameConversation, repo: Repository) -> dict:
    return repo.rename_conversation(conversation_id, payload.title)


@router.delete("/api/conversations/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: int, repo: Repository) -> None:
    repo.delete_conversation(conversation_id)


@router.post("/api/conversations/{conversation_id}/turns", response_model=SavedReply)
def create_turn(
    conversation_id: int,
    repo: Repository,
    question: Annotated[str, Form(max_length=1500)] = "",
    mode: Annotated[Literal["auto", "normal", "grounded"], Form()] = "auto",
    files: Annotated[list[UploadFile] | None, File()] = None,
    document_ids: Annotated[list[int] | None, Form()] = None,
) -> SavedReply:
    question = question.strip()
    files, document_ids = files or [], document_ids or []
    if len(files) + len(document_ids) > MAX_FILES:
        raise HTTPException(413, f"Mỗi tin nhắn đính kèm tối đa {MAX_FILES} tệp, mỗi tệp tối đa 5 MB.")
    if not question and not (files or document_ids):
        raise HTTPException(422, "Nhập câu hỏi hoặc đính kèm tệp.")
    try:
        uploads = [read_upload(file) for file in files]
        return send_turn(repo, conversation_id, question or "Đọc tài liệu đính kèm.", mode, uploads, document_ids)
    except ValueError as error:
        raise HTTPException(400, f"Chưa xử lý được yêu cầu. {error}") from error
    except LLMError as error:
        raise HTTPException(error.status_code, str(error)) from error


@router.get("/api/attachments/{document_id}")
def download_attachment(document_id: int, repo: Repository) -> FileResponse:
    with repo.connect() as db:
        document = repo.require_document(db, document_id)
    path = repo.uploads / document["storage_name"]
    if not path.is_file():
        raise RepositoryError("Không tìm thấy tệp gốc.")
    return FileResponse(path, filename=document["filename"], media_type="application/octet-stream")


@router.post("/api/memory/upload")
def upload_to_memory(
    repo: Repository,
    files: Annotated[list[UploadFile], File()],
) -> dict:
    if not files:
        raise HTTPException(422, "Vui lòng chọn ít nhất một tệp.")
    if len(files) > MAX_FILES:
        raise HTTPException(413, f"Mỗi lần tải lên tối đa {MAX_FILES} tệp, mỗi tệp tối đa 5 MB.")

    items = []
    try:
        for upload in files:
            filename, content = read_upload(upload)
            stored = store_document(repo, filename, content, reuse=True, learn=True)
            items.append(
                {
                    "memory_id": stored.get("memory_id"),
                    "filename": stored["filename"],
                    "review_reason": stored.get("review_reason"),
                }
            )
    except ValueError as error:
        raise HTTPException(400, f"Chưa đọc được tệp. {error}") from error
    return {"items": items}


@router.get("/api/memory")
def list_memory(repo: Repository, q: str = "") -> list[dict]:
    return MemoryRepository(repo).list_items(q[:200])


@router.get("/api/memory/{memory_id}")
def memory_detail(memory_id: int, repo: Repository) -> dict:
    return MemoryRepository(repo).get_item(memory_id)


@router.post("/api/memory/{memory_id}/reprocess")
def reprocess_document(memory_id: int, repo: Repository) -> dict:
    return reprocess_memory(repo, memory_id)


@router.delete("/api/memory/{memory_id}", status_code=204)
def forget_memory(memory_id: int, repo: Repository) -> None:
    MemoryRepository(repo).forget(memory_id)


@router.delete("/api/memory", status_code=204)
def clear_memory(repo: Repository) -> None:
    MemoryRepository(repo).forget()
