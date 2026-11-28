"""Index lifecycle against a real persistent Chroma, with deterministic fake embeddings."""

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

import app.vector_store as vector_store
from app.pdf_chunks import parse_pdf


@pytest.fixture
def parses(monkeypatch):
    """Index only the first chunks to keep the test fast, and count parses."""
    calls = []

    def small_parse(*args):
        calls.append(args)
        return parse_pdf(*args)[:12]

    monkeypatch.setattr(vector_store, "parse_pdf", small_parse)
    return calls


def test_index_is_built_once_and_reused(settings, parses):
    embeddings = DeterministicFakeEmbedding(size=16)
    store = vector_store.load_or_build_index(settings, embeddings)
    assert len(store.get(include=[])["ids"]) == 12
    assert len(store.similarity_search("privacy", k=3)) == 3

    vector_store.load_or_build_index(settings, embeddings)
    assert len(parses) == 1


def test_incomplete_index_is_rebuilt(settings, parses):
    embeddings = DeterministicFakeEmbedding(size=16)
    vector_store.load_or_build_index(settings, embeddings)
    fingerprint = vector_store.index_fingerprint(settings.document_path, settings)
    (settings.vector_db_path / fingerprint / "complete.json").unlink()

    store = vector_store.load_or_build_index(settings, embeddings)
    assert len(parses) == 2
    assert len(store.get(include=[])["ids"]) == 12
