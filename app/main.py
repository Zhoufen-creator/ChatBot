import os
from contextlib import asynccontextmanager
from hashlib import sha256
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import EMBEDDING_MODEL, PROJECT_DIR, RETRIEVAL_VERSION
from app.controllers.chat_controller import STATIC_DIR, router
from app.rag.generation import LLM_MODEL, LLM_PROVIDER
from app.repositories.chat_repository import ChatRepository, RepositoryError
from app.services.memory_service import sync_legacy_documents


def backend_build() -> str:
    digest = sha256()
    for path in sorted((PROJECT_DIR / "app").rglob("*.py")):
        digest.update(path.relative_to(PROJECT_DIR).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


@asynccontextmanager
async def lifespan(application: FastAPI):
    data_override = os.environ.get("CHATBOX_DATA_DIR")
    data_dir = Path(data_override).resolve() if data_override else PROJECT_DIR / "data"
    uploads = data_dir / "uploads" if data_override else PROJECT_DIR / "uploads"
    repository = ChatRepository(data_dir / "chatbox.sqlite3", uploads)
    repository.initialize()
    sync_legacy_documents(repository)
    application.state.repository = repository
    application.state.build = backend_build()
    yield


app = FastAPI(title="Chatbot AI", lifespan=lifespan)


@app.get("/api/version")
def backend_version(request: Request) -> dict:
    return {
        "build": request.app.state.build,
        "retrieval": RETRIEVAL_VERSION,
        "embedding_model": EMBEDDING_MODEL,
        "llm_provider": LLM_PROVIDER,
        "llm_model": LLM_MODEL,
    }


@app.exception_handler(RepositoryError)
async def handle_repository_error(_request: Request, error: RepositoryError) -> JSONResponse:
    return JSONResponse(status_code=error.status_code, content={"detail": str(error)})


app.include_router(router)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
