"""HTTP API for a private, single-user document chat."""

import logging
import secrets
import threading
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import delete, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.database import Message as StoredMessage
from app.database import get_db, init_db
from app.embeddings import OllamaEmbeddings
from app.pdf_chunks import pdf_title
from app.rag import MAX_ANSWER_TOKENS, RagPipeline
from app.settings import Settings, get_settings
from app.vector_store import load_or_build_index

logger = logging.getLogger(__name__)
bearer = HTTPBearer(auto_error=False)
# One answer at a time: the demo has one user and a paid, slow upstream.
rag_slot = threading.BoundedSemaphore(1)

DbSession = Annotated[Session, Depends(get_db)]


def build_rag(settings: Settings) -> RagPipeline:
    embeddings = OllamaEmbeddings(
        settings.embedding_model,
        settings.ollama_embedding_base_url,
        settings.embedding_query_prefix,
    )
    llm = ChatOpenAI(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
        max_completion_tokens=MAX_ANSWER_TOKENS,
    )
    return RagPipeline(load_or_build_index(settings, embeddings), llm, settings)


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncGenerator[None]:
    settings = get_settings()
    settings.require_secrets()
    init_db()
    # Indexing finishes before the server accepts requests.
    application.state.rag = build_rag(settings)
    yield


app = FastAPI(title="PDF RAG chat", version="2.0.0", lifespan=lifespan)


def require_token(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> None:
    expected = settings.api_token.get_secret_value()
    if not expected:
        raise HTTPException(status_code=503, detail="API access is not configured")
    if credentials is None or not secrets.compare_digest(credentials.credentials, expected):
        raise HTTPException(
            status_code=401, detail="Invalid API token", headers={"WWW-Authenticate": "Bearer"}
        )


def get_rag(request: Request) -> RagPipeline:
    rag: RagPipeline | None = getattr(request.app.state, "rag", None)
    if rag is None:
        raise HTTPException(status_code=503, detail="Document index is not ready")
    return rag


Authorized = Depends(require_token)


class Question(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    user_id: Literal["user"] = "user"

    @field_validator("text")
    @classmethod
    def strip_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Question must not be blank")
        return value.strip()


class ChatResponse(BaseModel):
    text: str
    timestamp: datetime
    user_id: str
    source: str = "document"


class ChatHistoryItem(BaseModel):
    id: int
    user_message: str
    bot_response: str
    timestamp: datetime
    user_id: str


class DocumentInfo(BaseModel):
    name: str
    filename: str


@app.get("/live")
def liveness() -> dict[str, str]:
    return {"status": "alive"}


@app.get("/health")
def readiness(request: Request, db: DbSession) -> dict[str, str]:
    """Checks SQL connectivity and the index, not the availability of model providers."""
    try:
        db.execute(text("SELECT 1"))
    except SQLAlchemyError:
        raise HTTPException(status_code=503, detail="Database is unavailable") from None
    get_rag(request)
    return {"status": "ready", "vector_db_status": "initialized"}


@app.post("/chat", dependencies=[Authorized])
def chat(
    question: Question, db: DbSession, rag: Annotated[RagPipeline, Depends(get_rag)]
) -> ChatResponse:
    # Sync handlers run in the thread pool, so SQL and RAG do not block the event loop.
    if not rag_slot.acquire(blocking=False):
        raise HTTPException(
            status_code=429, detail="Another answer is being generated; please retry"
        )
    try:
        answer = rag.answer(question.text)
    except Exception:
        logger.exception("Document answer generation failed")
        raise HTTPException(
            status_code=502, detail="Answer generation failed; please retry"
        ) from None
    finally:
        rag_slot.release()

    now = datetime.now(UTC)
    try:
        db.add(StoredMessage(user_message=question.text, bot_response=answer, timestamp=now))
        db.commit()
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Could not persist chat exchange")
        raise HTTPException(status_code=503, detail="Could not save the conversation") from None
    return ChatResponse(text=answer, timestamp=now, user_id="user")


@app.get("/history", dependencies=[Authorized])
def history(
    db: DbSession,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    before_id: Annotated[int | None, Query(ge=1)] = None,
) -> list[ChatHistoryItem]:
    """The latest exchanges in display order; ``before_id`` is an exclusive cursor."""
    query = select(StoredMessage).order_by(StoredMessage.id.desc()).limit(limit)
    if before_id is not None:
        query = query.where(StoredMessage.id < before_id)
    rows = db.scalars(query).all()
    return [
        ChatHistoryItem(
            id=row.id,
            user_message=row.user_message,
            bot_response=row.bot_response,
            timestamp=row.timestamp,
            user_id=row.user_id,
        )
        for row in reversed(rows)
    ]


@app.delete("/history", dependencies=[Authorized])
def clear_history(db: DbSession) -> dict[str, str]:
    try:
        db.execute(delete(StoredMessage))
        db.commit()
    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(status_code=503, detail="Could not clear the conversation") from None
    return {"message": "Chat history cleared"}


@app.get("/document-info", dependencies=[Authorized])
def document_info(settings: Annotated[Settings, Depends(get_settings)]) -> DocumentInfo:
    path = settings.document_path
    if not path.is_file():
        raise HTTPException(status_code=503, detail="Document is unavailable")
    return DocumentInfo(name=pdf_title(path), filename=path.name)
