"""Retrieval and context assembly, with a scripted chat model and an in-memory store."""

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.rag import MAX_CONTEXT_CHARS, NO_ANSWER, RagPipeline


def chunk(chunk_id: str, text: str = "text") -> Document:
    metadata = {"chunk_id": chunk_id, "citation": f"§{chunk_id}", "page_start": 1}
    return Document(page_content=text, metadata={**metadata, "part": "164", "subpart": "E"})


class Store:
    def __init__(self, hits: dict[str, list[Document]]) -> None:
        self.hits = hits
        self.queries: list[tuple[str, int]] = []

    def similarity_search(self, query: str, k: int) -> list[Document]:
        self.queries.append((query, k))
        return self.hits.get(query, [])


def pipeline(store, responses, settings):
    return RagPipeline(store, FakeListChatModel(responses=responses), settings)


def ids(documents: list[Document]) -> list[str]:
    return [d.metadata["chunk_id"] for d in documents]


def test_original_question_and_rewrites_are_searched_and_fused(settings):
    store = Store({"q": [chunk("a"), chunk("b")], "r1": [chunk("b"), chunk("c")]})
    rag = pipeline(store, ["r1\n\n r2 \n"], settings)
    documents = rag.retrieve("q")
    assert [query for query, _ in store.queries] == ["q", "r1", "r2"]
    assert all(k == settings.search_k for _, k in store.queries)
    # "b" is found by two queries, so it outranks the original question's top hit.
    assert ids(documents) == ["b", "a", "c"]


def test_rewrites_reach_the_context_when_the_question_fills_k(settings):
    settings = settings.model_copy(update={"search_k": 2})
    store = Store(
        {"q": [chunk("a"), chunk("b")], "r1": [chunk("c"), chunk("b")], "r2": [chunk("c")]}
    )
    rag = pipeline(store, ["r1\nr2"], settings)
    documents = rag.retrieve("q")
    context = rag.build_context(documents)
    assert ids(documents)[:2] == ["c", "b"]
    assert "[§c," in context
    assert "[§a," not in context


def test_answer_uses_cited_context(settings):
    store = Store({"q": [chunk("164.512", "Disclosures are permitted.")]})
    rag = pipeline(store, ["", "Grounded answer"], settings)
    assert rag.answer("q") == "Grounded answer"


def test_no_context_means_no_model_answer(settings):
    rag = pipeline(Store({}), ["rewrite"], settings)
    assert rag.answer("q") == NO_ANSWER


def test_context_respects_count_and_character_budget(settings):
    rag = pipeline(Store({}), [], settings.model_copy(update={"search_k": 2}))
    context = rag.build_context([chunk("a"), chunk("b"), chunk("c")])
    assert context.count("[§") == 2
    assert context.startswith("[§a, p.1] Part 164, Subpart E\ntext")

    big = "x" * (MAX_CONTEXT_CHARS // 2)
    assert rag.build_context([chunk("a", big), chunk("b", big)]).count("[§") == 1
