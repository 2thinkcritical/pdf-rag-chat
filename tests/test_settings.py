import pytest
from pydantic import SecretStr, ValidationError

from app.settings import Settings


def test_defaults_are_valid_without_environment():
    settings = Settings(_env_file=None)
    assert settings.search_k == 7
    assert settings.database_url.drivername == "postgresql+psycopg"


@pytest.mark.parametrize(
    "values",
    [{"search_k": 0}, {"search_k": 21}, {"chunk_overlap": 1200}, {"chunk_size": 20000}],
)
def test_invalid_retrieval_settings_are_rejected(values):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **values)


def test_startup_requires_a_long_token_and_a_database_password(settings):
    settings.require_secrets()
    with pytest.raises(RuntimeError, match="API_TOKEN"):
        settings.model_copy(update={"api_token": SecretStr("short")}).require_secrets()
    with pytest.raises(RuntimeError, match="POSTGRES_PASSWORD"):
        Settings(_env_file=None, api_token="x" * 32).require_secrets()


def test_secrets_are_not_shown_in_repr(settings):
    assert "test-password" not in repr(settings)
    assert "test-token" not in repr(settings)
