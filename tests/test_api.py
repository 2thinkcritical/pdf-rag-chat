"""HTTP tests use real SQLAlchemy/SQLite; LLM and startup indexing are replaced."""

import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from threading import Event

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import app.main as api
from app.database import Base, get_db

TOKEN = "test-token-" * 4


@pytest.fixture
def client(monkeypatch):
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)

    def database():
        with factory() as session:
            yield session

    @asynccontextmanager
    async def lifespan(app):
        yield

    monkeypatch.setattr(api.config, "API_TOKEN", TOKEN)
    monkeypatch.setattr(api, "get_vector_db", lambda: object())
    monkeypatch.setattr(
        api, "process_question", lambda question, store: "Answer [§164.512, p.88]"
    )
    monkeypatch.setattr(api.app.router, "lifespan_context", lifespan)
    api.app.dependency_overrides[get_db] = database
    with TestClient(api.app) as test_client:
        test_client.headers["Authorization"] = f"Bearer {TOKEN}"
        yield test_client
    api.app.dependency_overrides.clear()
    engine.dispose()


@pytest.mark.parametrize(
    "method,path",
    [
        ("get", "/history"),
        ("delete", "/history"),
        ("post", "/chat"),
        ("get", "/document-info"),
    ],
)
def test_requires_token(client, method, path):
    client.headers.clear()
    assert getattr(client, method)(path).status_code == 401


@pytest.mark.parametrize("text", ["", "   ", "x" * 4001])
def test_rejects_invalid_question(client, text):
    assert client.post("/chat", json={"text": text}).status_code == 422


def test_single_user_contract(client):
    assert (
        client.post("/chat", json={"text": "hello", "user_id": "bob"}).status_code
        == 422
    )


def test_chat_history_cursor_and_clear(client):
    for question in ["first", "second", "third"]:
        assert client.post("/chat", json={"text": question}).status_code == 200
    rows = client.get("/history?limit=2").json()
    assert [row["user_message"] for row in rows] == ["second", "third"]
    previous = client.get(f"/history?before_id={rows[0]['id']}").json()
    assert [row["user_message"] for row in previous] == ["first"]
    assert client.delete("/history").status_code == 200
    assert client.get("/history").json() == []


def test_provider_error_is_sanitized_and_not_saved(client, monkeypatch):
    def fail(*args):
        raise RuntimeError("secret-provider-detail")

    monkeypatch.setattr(api, "process_question", fail)
    response = client.post("/chat", json={"text": "hello"})
    assert response.status_code == 502
    assert "secret-provider-detail" not in response.text
    assert client.get("/history").json() == []


def test_database_failure_rolls_back(client):
    class FailingSession:
        rolled_back = False

        def add(self, row):
            pass

        def commit(self):
            raise SQLAlchemyError("secret-database-detail")

        def rollback(self):
            self.rolled_back = True

    session = FailingSession()
    api.app.dependency_overrides[get_db] = lambda: session
    response = client.post("/chat", json={"text": "hello"})
    assert response.status_code == 503
    assert session.rolled_back
    assert "secret-database-detail" not in response.text


def test_readiness_and_liveness(client, monkeypatch):
    assert client.get("/health").status_code == 200
    monkeypatch.setattr(api, "get_vector_db", lambda: None)
    assert client.get("/health").status_code == 503
    assert client.get("/live").status_code == 200
    assert client.post("/chat", json={"text": "hello"}).status_code == 503


def test_slow_rag_keeps_liveness_available_and_rejects_second_chat(client, monkeypatch):
    entered, release = Event(), Event()

    def slow(*args):
        entered.set()
        assert release.wait(5)
        return "answer"

    monkeypatch.setattr(api, "process_question", slow)
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(client.post, "/chat", json={"text": "hello"})
        try:
            assert entered.wait(3)
            start = time.monotonic()
            assert client.get("/live").status_code == 200
            assert time.monotonic() - start < 1
            assert client.post("/chat", json={"text": "second"}).status_code == 429
        finally:
            release.set()
        assert pending.result().status_code == 200
