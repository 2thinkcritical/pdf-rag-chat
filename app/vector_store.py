"""Persistent Chroma indexes keyed by document content and indexing configuration.

Each fingerprint gets its own directory. A ``complete.json`` marker is written
last, so an interrupted build is never served and is rebuilt on the next start.
"""

import hashlib
import json
import logging
from pathlib import Path

from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from app.pdf_chunks import PARSER_VERSION, parse_pdf
from app.settings import Settings

logger = logging.getLogger(__name__)

COLLECTION = "document"
BATCH_SIZE = 128
EMBEDDING_ADAPTER_VERSION = 2  # 2: unprefixed passages via /api/embed


def index_fingerprint(pdf_path: Path, settings: Settings) -> str:
    parameters = {
        "pdf_sha256": hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
        "model": settings.embedding_model,
        "embedding_url": settings.ollama_embedding_base_url,
        "chunk_size": settings.chunk_size,
        "overlap": settings.chunk_overlap,
        "parser_version": PARSER_VERSION,
        "embedding_adapter": EMBEDDING_ADAPTER_VERSION,
    }
    return hashlib.sha256(json.dumps(parameters, sort_keys=True).encode()).hexdigest()


def load_or_build_index(settings: Settings, embeddings: Embeddings) -> Chroma:
    """Open the index for the current document and settings, building it if needed."""
    fingerprint = index_fingerprint(settings.document_path, settings)
    directory = settings.vector_db_path / fingerprint
    marker = directory / "complete.json"
    store = _open(directory, embeddings)
    if _is_complete(store, marker, fingerprint):
        logger.info("Using document index %s", fingerprint[:12])
        return store

    # An incomplete or inconsistent collection must never be served.
    marker.unlink(missing_ok=True)
    store.delete_collection()
    store = _open(directory, embeddings)
    documents = parse_pdf(settings.document_path, settings.chunk_size, settings.chunk_overlap)
    # Deterministic IDs make a retried build idempotent.
    for start in range(0, len(documents), BATCH_SIZE):
        batch = documents[start : start + BATCH_SIZE]
        store.add_documents(batch, ids=[document.metadata["chunk_id"] for document in batch])
    if _count(store) != len(documents):
        raise RuntimeError("Document index count does not match parsed chunks")

    temporary = directory / "complete.tmp"
    temporary.write_text(json.dumps({"fingerprint": fingerprint, "chunks": len(documents)}))
    temporary.replace(marker)
    logger.info("Document index ready: chunks=%d fingerprint=%s", len(documents), fingerprint[:12])
    return store


def _open(directory: Path, embeddings: Embeddings) -> Chroma:
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(directory),
        client_settings=ChromaSettings(anonymized_telemetry=False, is_persistent=True),
    )


def _count(store: Chroma) -> int:
    return len(store.get(include=[])["ids"])


def _is_complete(store: Chroma, marker: Path, fingerprint: str) -> bool:
    try:
        manifest = json.loads(marker.read_text())
    except (OSError, ValueError):
        return False
    return bool(
        isinstance(manifest, dict)
        and manifest.get("fingerprint") == fingerprint
        and manifest.get("chunks") == _count(store)
    )
