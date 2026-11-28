import pytest

from app.settings import PROJECT_ROOT, Settings

TOKEN = "test-token-" * 4
DOCUMENT = PROJECT_ROOT / "app" / "resources" / "hipaa-combined.pdf"


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        api_token=TOKEN,
        postgres_password="test-password",
        vector_db_path=tmp_path / "vector_db",
        document_path=DOCUMENT,
    )
