"""Ollama embedding adapter: batched requests with explicit connect/read timeouts."""

import requests
from langchain_core.embeddings import Embeddings

# mxbai-embed-large expects this instruction on queries and nothing on passages.
DEFAULT_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
TIMEOUT = (5, 120)  # connect, read: a batch of passages can take a while


class OllamaEmbeddings(Embeddings):
    def __init__(self, model: str, base_url: str, query_prefix: str = DEFAULT_QUERY_PREFIX) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.query_prefix = query_prefix

    def _embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = requests.post(
            f"{self.base_url}/api/embed",
            json={"model": self.model, "input": texts},
            timeout=TIMEOUT,
        )
        response.raise_for_status()
        vectors = response.json().get("embeddings")
        if (
            not isinstance(vectors, list)
            or len(vectors) != len(texts)
            or not all(isinstance(vector, list) and vector for vector in vectors)
        ):
            raise ValueError("Ollama returned an empty or invalid embedding")
        return [[float(number) for number in vector] for vector in vectors]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self.query_prefix + text])[0]
