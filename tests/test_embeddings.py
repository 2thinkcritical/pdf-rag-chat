import pytest

import app.embeddings as embeddings


class Response:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


def test_prefixes_and_timeouts(monkeypatch):
    calls = []

    def post(url, json, timeout):
        calls.append((url, json, timeout))
        return Response({"embedding": [1, 2.5]})

    monkeypatch.setattr(embeddings.requests, "post", post)
    client = embeddings.OllamaEmbeddings("model", "http://ollama:11434/")
    assert client.embed_documents(["passage text"]) == [[1.0, 2.5]]
    assert client.embed_query("question") == [1.0, 2.5]
    assert [call[1]["prompt"] for call in calls] == ["passage: passage text", "query: question"]
    assert calls[0][0] == "http://ollama:11434/api/embeddings"
    assert calls[0][2] == (5, 30)


@pytest.mark.parametrize("payload", [{}, {"embedding": []}, {"embedding": "nope"}])
def test_invalid_embedding_is_an_error(monkeypatch, payload):
    monkeypatch.setattr(embeddings.requests, "post", lambda *a, **k: Response(payload))
    with pytest.raises(ValueError, match="invalid embedding"):
        embeddings.OllamaEmbeddings("model", "http://ollama").embed_query("q")
