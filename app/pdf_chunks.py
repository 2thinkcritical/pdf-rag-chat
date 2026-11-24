"""Page-accurate section chunks for the bundled March 2013 HIPAA PDF.

The document has a global TOC and a Contents/Source preamble for each Part.
This parser deliberately targets that layout; it is not a general PDF parser.
"""

import hashlib
import re
from pathlib import Path

import fitz
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

PARSER_VERSION = 2
PART = re.compile(r"^PART\s+(\d{3})[—–-]")
SECTION = re.compile(r"^§\s*(\d{3}\.\d+)\s{2,}(.+)")
SUBPART = re.compile(r"^Subpart\s+([A-Z])(?:[—– -]|$)")


def parse_pdf(pdf_path: str, chunk_size: int, chunk_overlap: int) -> list[Document]:
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("Require 0 <= CHUNK_OVERLAP < CHUNK_SIZE")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    documents: list[Document] = []
    part, subpart, section, title = "", "", "", ""
    in_preamble = True
    saw_source = False
    page_number, segment = 0, 0
    buffer: list[str] = []

    def flush() -> None:
        nonlocal segment
        text = "\n".join(buffer).strip()
        if text and section:
            segment += 1
            for index, chunk in enumerate(splitter.split_text(text)):
                identity = f"{page_number}:{segment}:{index}:{section}:{chunk}"
                documents.append(
                    Document(
                        page_content=chunk,
                        metadata={
                            "part": part,
                            "subpart": subpart,
                            "section": section,
                            "title": title,
                            "citation": f"§{section}",
                            "page_start": page_number,
                            "page_end": page_number,
                            "chunk_id": hashlib.sha256(identity.encode()).hexdigest(),
                            "source": Path(pdf_path).name,
                        },
                    )
                )
        buffer.clear()

    with fitz.open(pdf_path) as pdf:
        for page in pdf:
            page_number = page.number + 1
            # The first four lines are the running title, date, whitespace and page number.
            lines = page.get_text("text").splitlines()[4:]
            buffer = []
            segment = 0

            for line in lines:
                line = line.rstrip()
                # Only uppercase Part headings without dot leaders denote body boundaries.
                if match := PART.match(line):
                    if ".." not in line:
                        flush()
                        part, subpart, section, title = match[1], "", "", ""
                        in_preamble, saw_source = True, False
                if in_preamble:
                    if line.startswith("SOURCE:"):
                        saw_source = True
                    if saw_source and SUBPART.match(line):
                        in_preamble = False
                    else:
                        continue
                if match := SUBPART.match(line):
                    flush()
                    subpart, section, title = match[1], "", ""
                if match := SECTION.match(line):
                    flush()
                    section, title = match[1], match[2].strip()
                    # Derive Part from the section identifier, never from inline references.
                    part = section.split(".")[0]
                buffer.append(line)
            flush()
    if not documents:
        raise ValueError("No HIPAA body sections found; document layout is unsupported")
    return documents
