"""Chat history storage. The engine is created on first use, not at import."""

from collections.abc import Iterator
from datetime import UTC, datetime
from functools import cache

from sqlalchemy import DateTime, Engine, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from app.settings import get_settings


class Base(DeclarativeBase):
    pass


class Message(Base):
    """One question/answer exchange."""

    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_message: Mapped[str] = mapped_column(Text)
    bot_response: Mapped[str] = mapped_column(Text)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    user_id: Mapped[str] = mapped_column(String(50), default="user")


@cache
def get_engine() -> Engine:
    return create_engine(
        get_settings().database_url, pool_pre_ping=True, connect_args={"connect_timeout": 5}
    )


@cache
def _session_factory() -> sessionmaker[Session]:
    return sessionmaker(bind=get_engine(), autoflush=False)


def get_db() -> Iterator[Session]:
    """FastAPI dependency yielding a session that is closed after the request."""
    with _session_factory()() as session:
        yield session


def init_db() -> None:
    """Create the single table. A schema this small does not warrant migrations yet."""
    Base.metadata.create_all(bind=get_engine())
