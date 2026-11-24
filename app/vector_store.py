"""Persistent indexes keyed by document content and embedding/chunk configuration."""

import hashlib
import json
import logging
import os
from pathlib import Path

from langchain_community.vectorstores import Chroma

from app.config import config
from app.embeddings import OllamaEmbeddings
from app.pdf_chunks import PARSER_VERSION, parse_pdf

os.environ["ANONYMIZED_TELEMETRY"] = "False"
logger = logging.getLogger(__name__)
vector_db: Chroma | None = None


def index_fingerprint(pdf_path: str) -> str:
    parameters = {
        "pdf_sha256": hashlib.sha256(Path(pdf_path).read_bytes()).hexdigest(),
        "model": config.EMBEDDING_MODEL,
        "embedding_url": config.OLLAMA_EMBEDDING_BASE_URL,
        "chunk_size": config.CHUNK_SIZE,
        "overlap": config.CHUNK_OVERLAP,
        "parser_version": PARSER_VERSION,
        "embedding_adapter": 1,
    }
    return hashlib.sha256(json.dumps(parameters, sort_keys=True).encode()).hexdigest()


def initialize_vector_db() -> Chroma:
    global vector_db
    pdf_path = config.get_document_path()
    fingerprint = index_fingerprint(pdf_path)
    directory = Path(config.VECTOR_DB_PATH) / fingerprint
    marker = directory / "complete.json"
    embeddings = OllamaEmbeddings(
        model=config.EMBEDDING_MODEL, base_url=config.OLLAMA_EMBEDDING_BASE_URL
    )
    store = Chroma(
        collection_name="document",
        embedding_function=embeddings,
        persist_directory=str(directory),
    )
    if marker.exists():
        manifest = json.loads(marker.read_text())
        if (
            store._collection.count() == manifest["chunks"]
            and manifest["fingerprint"] == fingerprint
        ):
            vector_db = store
            return store
    # An incomplete or inconsistent collection must never be served.
    marker.unlink(missing_ok=True)
    store.delete_collection()
    store = Chroma(
        collection_name="document",
        embedding_function=embeddings,
        persist_directory=str(directory),
    )
    documents = parse_pdf(pdf_path, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    # Deterministic IDs make retries after an interrupted build idempotent.
    for start in range(0, len(documents), 128):
        batch = documents[start : start + 128]
        store.add_documents(
            batch, ids=[document.metadata["chunk_id"] for document in batch]
        )
    store.persist()
    if store._collection.count() != len(documents):
        raise RuntimeError("Document index count does not match parsed chunks")
    manifest = {"fingerprint": fingerprint, "chunks": len(documents)}
    temporary = directory / "complete.tmp"
    temporary.write_text(json.dumps(manifest))
    temporary.replace(marker)
    vector_db = store
    logger.info(
        "Document index ready: chunks=%d fingerprint=%s",
        len(documents),
        fingerprint[:12],
    )
    return store


def get_vector_db() -> Chroma | None:
    return vector_db
