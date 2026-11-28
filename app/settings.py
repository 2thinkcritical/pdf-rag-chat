"""Application settings, read from the environment (and ``.env`` for local runs)."""

from functools import cache
from pathlib import Path
from typing import Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL

from app.embeddings import DEFAULT_QUERY_PREFIX

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MIN_TOKEN_LENGTH = 32


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", extra="ignore")

    api_token: SecretStr = SecretStr("")

    document_path: Path = PROJECT_ROOT / "app" / "resources" / "hipaa-combined.pdf"
    vector_db_path: Path = PROJECT_ROOT / "vector_db"

    postgres_db: str = "chatdb"
    postgres_user: str = "chatuser"
    postgres_password: SecretStr = SecretStr("")
    postgres_host: str = "127.0.0.1"
    postgres_port: int = 5432

    embedding_model: str = "mxbai-embed-large"
    ollama_embedding_base_url: str = "http://host.docker.internal:11434"
    # Instruction prepended to questions only; the default suits mxbai-embed-large.
    embedding_query_prefix: str = DEFAULT_QUERY_PREFIX
    chunk_size: int = Field(default=1200, gt=0, le=12000)
    chunk_overlap: int = Field(default=200, ge=0)
    search_k: int = Field(default=7, ge=1, le=20)

    llm_model: str = "gpt-4.1"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_timeout_seconds: float = 30
    llm_max_retries: int = 1

    @model_validator(mode="after")
    def _overlap_below_chunk_size(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return self

    def require_secrets(self) -> None:
        """Fail fast at startup instead of serving an unprotected or unusable API."""
        if len(self.api_token.get_secret_value()) < MIN_TOKEN_LENGTH:
            raise RuntimeError(f"API_TOKEN must contain at least {MIN_TOKEN_LENGTH} characters")
        if not self.postgres_password.get_secret_value():
            raise RuntimeError("POSTGRES_PASSWORD must be set")

    @property
    def database_url(self) -> URL:
        return URL.create(
            "postgresql+psycopg",
            username=self.postgres_user,
            password=self.postgres_password.get_secret_value(),
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        )


@cache
def get_settings() -> Settings:
    return Settings()
