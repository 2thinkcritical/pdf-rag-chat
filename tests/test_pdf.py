from pathlib import Path

import fitz
import pytest

from app.config import config
from app.pdf_chunks import parse_pdf
from app.vector_store import index_fingerprint


@pytest.fixture(scope="module")
def chunks():
    return parse_pdf(config.get_document_path(), 1200, 200)


def test_sections_have_correct_part_unique_ids_and_exact_page_text(chunks):
    assert len(chunks) > 400
    assert len({d.metadata["chunk_id"] for d in chunks}) == len(chunks)
    with fitz.open(config.get_document_path()) as pdf:
        for document in chunks:
            meta = document.metadata
            assert meta["part"] == meta["section"].split(".")[0]
            assert meta["page_start"] == meta["page_end"]
            assert meta["page_start"] >= 10
            assert " ".join(document.page_content.split()) in " ".join(
                pdf[meta["page_start"] - 1].get_text().split()
            )
            assert len(document.page_content) <= 1200


def test_body_section_not_toc_or_inline_reference(chunks):
    target = [d for d in chunks if d.metadata["section"] == "164.512"]
    assert target
    assert {d.metadata["part"] for d in target} == {"164"}
    assert {d.metadata["subpart"] for d in target} == {"E"}
    assert min(d.metadata["page_start"] for d in target) == 88
    assert max(d.metadata["page_end"] for d in target) == 96
    definitions = [d for d in chunks if d.metadata["section"] == "160.103"]
    assert min(d.metadata["page_start"] for d in definitions) == 11


def test_fingerprint_changes_with_document_and_config(tmp_path, monkeypatch):
    pdf = tmp_path / "document.pdf"
    pdf.write_bytes(Path(config.get_document_path()).read_bytes())
    original = index_fingerprint(str(pdf))
    monkeypatch.setattr(config, "CHUNK_SIZE", 1000)
    assert index_fingerprint(str(pdf)) != original
    monkeypatch.setattr(config, "CHUNK_SIZE", 1200)
    pdf.write_bytes(pdf.read_bytes() + b"\n")
    assert index_fingerprint(str(pdf)) != original


def test_reject_invalid_chunk_settings():
    with pytest.raises(ValueError):
        parse_pdf(config.get_document_path(), 200, 200)
