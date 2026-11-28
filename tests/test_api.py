"""HTTP tests use real SQLAlchemy on SQLite; the RAG pipeline and startup are replaced."""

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
from app.settings import get_settings
from tests.conftest import TOKEN


class FakeRag:
    def __init__(self) -> None:
        self.answer_fn = lambda question: "Answer [§164.512, p.88]"

    def answer(self, question: str) -> str:
        return self.answer_fn(question)


@pytest.fixture
def rag():
    return FakeRag()


@pytest.fixture
def client(settings, rag):
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)

    def database():
        with factory() as session:
            yield session

    @asynccontextmanager
    async def lifespan(application):
        application.state.rag = rag
        yield
        application.state.rag = None

    original = api.app.router.lifespan_context
    api.app.router.lifespan_context = lifespan
    api.app.dependency_overrides[get_db] = database
    api.app.dependency_overrides[get_settings] = lambda: settings
    with TestClient(api.app) as test_client:
        test_client.headers["Authorization"] = f"Bearer {TOKEN}"
        yield test_client
    api.app.dependency_overrides.clear()
    api.app.router.lifespan_context = original
    engine.dispose()


@pytest.mark.parametrize(
    ("method", "path"),
    [("get", "/history"), ("delete", "/history"), ("post", "/chat"), ("get", "/document-info")],
)
def test_requires_token(client, method, path):
    client.headers.clear()
    assert getattr(client, method)(path).status_code == 401


def test_wrong_token_is_rejected(client):
    client.headers["Authorization"] = "Bearer " + "x" * 44
    assert client.get("/history").status_code == 401


@pytest.mark.parametrize("text", ["", "   ", "x" * 4001])
def test_rejects_invalid_question(client, text):
    assert client.post("/chat", json={"text": text}).status_code == 422


def test_single_user_contract(client):
    assert client.post("/chat", json={"text": "hello", "user_id": "bob"}).status_code == 422


def test_question_is_stripped_and_answer_saved(client, rag):
    seen = []
    rag.answer_fn = lambda question: seen.append(question) or "answer"
    response = client.post("/chat", json={"text": "  what is PHI?  "})
    assert response.status_code == 200
    assert response.json()["text"] == "answer"
    assert seen == ["what is PHI?"]
    assert client.get("/history").json()[0]["user_message"] == "what is PHI?"


def test_chat_history_cursor_and_clear(client):
    for question in ["first", "second", "third"]:
        assert client.post("/chat", json={"text": question}).status_code == 200
    rows = client.get("/history?limit=2").json()
    assert [row["user_message"] for row in rows] == ["second", "third"]
    previous = client.get(f"/history?before_id={rows[0]['id']}").json()
    assert [row["user_message"] for row in previous] == ["first"]
    assert client.delete("/history").status_code == 200
    assert client.get("/history").json() == []


def test_provider_error_is_sanitized_and_not_saved(client, rag):
    def fail(question):
        raise RuntimeError("secret-provider-detail")

    rag.answer_fn = fail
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


def test_readiness_and_liveness(client):
    assert client.get("/health").status_code == 200
    api.app.state.rag = None
    assert client.get("/health").status_code == 503
    assert client.get("/live").status_code == 200
    assert client.post("/chat", json={"text": "hello"}).status_code == 503


def test_document_info(client):
    response = client.get("/document-info")
    assert response.status_code == 200
    assert response.json()["filename"] == "hipaa-combined.pdf"


def test_slow_rag_keeps_liveness_available_and_rejects_second_chat(client, rag):
    entered, release = Event(), Event()

    def slow(question):
        entered.set()
        assert release.wait(5)
        return "answer"

    rag.answer_fn = slow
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
