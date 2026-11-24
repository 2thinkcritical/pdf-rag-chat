"""Bounded retrieval and answer generation; content is not written to application logs."""

import logging
import time

from langchain.prompts import ChatPromptTemplate, PromptTemplate
from langchain.retrievers import MultiQueryRetriever
from langchain.schema.output_parser import StrOutputParser
from langchain_community.chat_models import ChatOpenAI
from langchain_community.vectorstores import Chroma

from app.config import config
from app.prompts import get_prompt

logger = logging.getLogger(__name__)
MAX_CONTEXT_CHARS = 24000


def process_question(question: str, vector_db: Chroma) -> str:
    start = time.monotonic()
    llm = ChatOpenAI(
        model=config.LLM_MODEL,
        temperature=config.LLM_TEMPERATURE,
        timeout=30,
        max_retries=1,
        max_tokens=1200,
    )
    query_prompt = get_prompt("multi_query_retriever")
    rag_prompt = get_prompt("rag_prompt")
    if query_prompt is None or rag_prompt is None:
        raise RuntimeError("Required RAG prompt is missing")
    retriever = MultiQueryRetriever.from_llm(
        vector_db.as_retriever(search_kwargs={"k": config.SEARCH_K}),
        llm,
        prompt=PromptTemplate(input_variables=["question"], template=query_prompt),
        include_original=True,
    )
    documents = retriever.invoke(question)
    parts: list[str] = []
    length = 0
    for document in documents:
        metadata = document.metadata
        part = (
            f"[{metadata['citation']}, p.{metadata['page_start']}] "
            f"Part {metadata['part']}, Subpart {metadata['subpart']}\n{document.page_content}"
        )
        if length + len(part) > MAX_CONTEXT_CHARS:
            break
        parts.append(part)
        length += len(part)
        if len(parts) >= config.SEARCH_K:
            break
    if not parts:
        return "I don't know."
    messages = ChatPromptTemplate.from_template(rag_prompt).format_messages(
        context="\n\n".join(parts), question=question
    )
    answer: str = StrOutputParser().invoke(llm.invoke(messages))
    logger.info(
        "Answer generated: chunks=%d elapsed_seconds=%.3f",
        len(parts),
        time.monotonic() - start,
    )
    return answer
