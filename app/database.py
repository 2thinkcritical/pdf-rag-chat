from collections.abc import Generator
from datetime import datetime

from sqlalchemy import DateTime, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from app.config import get_database_url

# Получаем URL базы данных из конфигурации
DATABASE_URL = get_database_url()

# Создаем движок SQLAlchemy
engine = create_engine(
    DATABASE_URL, pool_pre_ping=True, connect_args={"connect_timeout": 5}
)

# Создаем фабрику сессий
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Создаем базовый класс для моделей


class Base(DeclarativeBase):
    pass


class Message(Base):
    """Модель для хранения сообщений чата"""

    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_message: Mapped[str] = mapped_column(Text)
    bot_response: Mapped[str] = mapped_column(Text)
    timestamp: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    user_id: Mapped[str] = mapped_column(String(50), default="user")


def get_db() -> Generator[Session, None, None]:
    """Получить сессию базы данных"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Инициализировать базу данных (создать таблицы)"""
    Base.metadata.create_all(bind=engine)
