import pytest

import app.embeddings as embeddings


class Response:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


def test_batched_requests_prefix_only_queries(monkeypatch):
    calls = []

    def post(url, json, timeout):
        calls.append((url, json, timeout))
        return Response({"embeddings": [[1, 2.5]] * len(json["input"])})

    monkeypatch.setattr(embeddings.requests, "post", post)
    client = embeddings.OllamaEmbeddings("model", "http://ollama:11434/", query_prefix="Q: ")
    assert client.embed_documents(["one", "two"]) == [[1.0, 2.5], [1.0, 2.5]]
    assert client.embed_query("question") == [1.0, 2.5]
    assert client.embed_documents([]) == []
    assert [call[1]["input"] for call in calls] == [["one", "two"], ["Q: question"]]
    assert calls[0][0] == "http://ollama:11434/api/embed"
    assert calls[0][2] == embeddings.TIMEOUT


def test_default_query_prefix_suits_mxbai():
    client = embeddings.OllamaEmbeddings("mxbai-embed-large", "http://ollama")
    assert client.query_prefix.startswith("Represent this sentence")


@pytest.mark.parametrize(
    "payload", [{}, {"embeddings": []}, {"embeddings": [[]]}, {"embeddings": "nope"}]
)
def test_invalid_embedding_is_an_error(monkeypatch, payload):
    monkeypatch.setattr(embeddings.requests, "post", lambda *a, **k: Response(payload))
    with pytest.raises(ValueError, match="invalid embedding"):
        embeddings.OllamaEmbeddings("model", "http://ollama").embed_query("q")
