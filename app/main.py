"""HTTP API for a private, single-user document chat."""

import logging
import secrets
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import AsyncIterator, Literal

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.config import config, get_document_path
from app.database import Message as DBMessage
from app.database import get_db, init_db
from app.document_utils import get_pdf_info
from app.process_question import process_question
from app.vector_store import get_vector_db, initialize_vector_db

logger = logging.getLogger(__name__)
bearer = HTTPBearer(auto_error=False)
rag_slot = threading.BoundedSemaphore(1)


def require_token(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
) -> None:
    if not config.API_TOKEN:
        raise HTTPException(status_code=503, detail="API access is not configured")
    if credentials is None or not secrets.compare_digest(
        credentials.credentials, config.API_TOKEN
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid API token",
            headers={"WWW-Authenticate": "Bearer"},
        )


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    if len(config.API_TOKEN) < 32:
        raise RuntimeError("API_TOKEN must contain at least 32 characters")
    if not 1 <= config.SEARCH_K <= 20:
        raise RuntimeError("SEARCH_K must be between 1 and 20")
    if not 0 <= config.CHUNK_OVERLAP < config.CHUNK_SIZE <= 12000:
        raise RuntimeError("Require 0 <= CHUNK_OVERLAP < CHUNK_SIZE <= 12000")
    # Startup runs before requests are accepted.
    init_db()
    initialize_vector_db()
    yield


app = FastAPI(title="Raft document chat", version="1.1.0", lifespan=lifespan)


class Message(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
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


@app.post("/chat", response_model=ChatResponse, dependencies=[Depends(require_token)])
def chat_with_document(message: Message, db: Session = Depends(get_db)) -> ChatResponse:
    # Sync handlers run in Starlette's thread pool; SQL and RAG do not block the event loop.
    vector_db = get_vector_db()
    if vector_db is None:
        raise HTTPException(status_code=503, detail="Document index is not ready")
    if not rag_slot.acquire(blocking=False):
        raise HTTPException(
            status_code=429, detail="Another answer is being generated; please retry"
        )
    try:
        answer = process_question(message.text, vector_db)
    except Exception:
        logger.exception("Document answer generation failed")
        raise HTTPException(
            status_code=502, detail="Answer generation failed; please retry"
        ) from None
    finally:
        rag_slot.release()
    now = datetime.now(timezone.utc)
    try:
        db.add(
            DBMessage(
                user_message=message.text,
                bot_response=answer,
                timestamp=now,
                user_id="user",
            )
        )
        db.commit()
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Could not persist chat exchange")
        raise HTTPException(
            status_code=503, detail="Could not save the conversation"
        ) from None
    return ChatResponse(text=answer, timestamp=now, user_id="user")


@app.get(
    "/history",
    response_model=list[ChatHistoryItem],
    dependencies=[Depends(require_token)],
)
def get_chat_history(
    limit: int = Query(50, ge=1, le=200),
    before_id: int | None = Query(None, ge=1),
    db: Session = Depends(get_db),
) -> list[ChatHistoryItem]:
    """Return the latest exchanges in display order; before_id is an exclusive cursor."""
    query = db.query(DBMessage)
    if before_id is not None:
        query = query.filter(DBMessage.id < before_id)
    rows = query.order_by(DBMessage.id.desc()).limit(limit).all()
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


@app.delete("/history", dependencies=[Depends(require_token)])
def clear_chat_history(db: Session = Depends(get_db)) -> dict[str, str]:
    try:
        db.query(DBMessage).delete()
        db.commit()
    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(
            status_code=503, detail="Could not clear the conversation"
        ) from None
    return {"message": "История чата очищена"}


@app.get(
    "/document-info", response_model=DocumentInfo, dependencies=[Depends(require_token)]
)
def get_document_info() -> DocumentInfo:
    info = get_pdf_info(get_document_path())
    if "filename" not in info:
        raise HTTPException(status_code=503, detail="Document is unavailable")
    return DocumentInfo(name=info["name"], filename=info["filename"])


@app.get("/health")
def health_check(db: Session = Depends(get_db)) -> dict[str, str]:
    """Readiness checks local SQL connectivity and the initialized index, not provider availability."""
    try:
        db.execute(text("SELECT 1"))
    except SQLAlchemyError:
        raise HTTPException(status_code=503, detail="Database is unavailable") from None
    if get_vector_db() is None:
        raise HTTPException(status_code=503, detail="Document index is not ready")
    return {"status": "ready", "vector_db_status": "initialized"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
