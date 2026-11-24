"""Ollama embedding adapter with explicit connect/read timeouts."""

import requests
from langchain_core.embeddings import Embeddings


class OllamaEmbeddings(Embeddings):
    def __init__(self, model: str, base_url: str) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")

    def _embed(self, value: str) -> list[float]:
        response = requests.post(
            f"{self.base_url}/api/embeddings",
            json={"model": self.model, "prompt": value},
            timeout=(5, 30),
        )
        response.raise_for_status()
        embedding = response.json().get("embedding")
        if not isinstance(embedding, list) or not embedding:
            raise ValueError("Ollama returned an empty or invalid embedding")
        return [float(number) for number in embedding]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed("passage: " + text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed("query: " + text)
