"""Retrieval and answer generation over the indexed document.

Question and answer text is never written to the application log.
"""

import logging
import time
from functools import cache
from importlib.resources import files
from typing import Protocol

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate

from app.settings import Settings

logger = logging.getLogger(__name__)

MAX_CONTEXT_CHARS = 24_000
MAX_ANSWER_TOKENS = 1200
NO_ANSWER = "I don't know."


class SearchableStore(Protocol):
    def similarity_search(self, query: str, k: int) -> list[Document]: ...


@cache
def load_prompt(name: str) -> str:
    return files("app").joinpath("prompts", f"{name}.txt").read_text(encoding="utf-8").strip()


class RagPipeline:
    """Multi-query retrieval followed by a grounded, cited answer.

    The model first rewrites the question several ways to improve recall; the
    union of hits (deduplicated by chunk, in rank order) is trimmed to a context
    budget and passed to the answer prompt.
    """

    def __init__(self, store: SearchableStore, llm: BaseChatModel, settings: Settings) -> None:
        self.store = store
        self.search_k = settings.search_k
        parser = StrOutputParser()
        self._rewrite = PromptTemplate.from_template(load_prompt("query_rewrites")) | llm | parser
        self._answer = ChatPromptTemplate.from_template(load_prompt("answer")) | llm | parser

    def answer(self, question: str) -> str:
        started = time.monotonic()
        context = self.build_context(self.retrieve(question))
        if not context:
            return NO_ANSWER
        answer = self._answer.invoke({"context": context, "question": question})
        logger.info(
            "Answer generated: context_chars=%d elapsed_seconds=%.3f",
            len(context),
            time.monotonic() - started,
        )
        return answer

    def retrieve(self, question: str) -> list[Document]:
        rewrites = self._rewrite.invoke({"question": question}).splitlines()
        queries = [question, *(line.strip() for line in rewrites if line.strip())]
        unique: dict[str, Document] = {}
        for query in queries:
            for document in self.store.similarity_search(query, k=self.search_k):
                unique.setdefault(document.metadata["chunk_id"], document)
        return list(unique.values())

    def build_context(self, documents: list[Document]) -> str:
        """Cited passages, at most ``search_k`` of them and within the character budget."""
        parts: list[str] = []
        length = 0
        for document in documents[: self.search_k]:
            meta = document.metadata
            part = (
                f"[{meta['citation']}, p.{meta['page_start']}] "
                f"Part {meta['part']}, Subpart {meta['subpart']}\n{document.page_content}"
            )
            if length + len(part) > MAX_CONTEXT_CHARS:
                break
            parts.append(part)
            length += len(part)
        return "\n\n".join(parts)
