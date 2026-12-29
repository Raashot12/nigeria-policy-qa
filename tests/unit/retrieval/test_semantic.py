"""Spec tests for SemanticRetriever, Stage 3 part 1, Task 7.

They use FakeEmbedder (tests/fakes.py): texts that share words get similar vectors. That is
enough to check the wiring (embed, store, search, hits) quickly and without a model download.
"""

import pytest

from policy_qa.core.exceptions import QueryError
from policy_qa.core.interfaces import Retriever
from policy_qa.core.models import Chunk
from policy_qa.retrieval.semantic import SemanticRetriever
from tests.fakes import FakeEmbedder

SCHOOLS = "The 2026 budget allocates more money to schools and universities."
HOSPITALS = "Hospitals will receive new equipment."
ROADS = "Bridges will be repaired before the rainy season."


@pytest.fixture
def chunks() -> list[Chunk]:
    texts = [(SCHOOLS, 1), (HOSPITALS, 3), (ROADS, 4)]
    return [Chunk(f"r:p{page}:c0", "r", text, 0, len(text), page) for text, page in texts]


@pytest.fixture
def retriever(chunks: list[Chunk]) -> SemanticRetriever:
    r = SemanticRetriever(FakeEmbedder())
    r.index(chunks)
    return r


def test_is_a_retriever() -> None:
    assert isinstance(SemanticRetriever(FakeEmbedder()), Retriever)


def test_finds_the_passage_that_shares_words(retriever: SemanticRetriever) -> None:
    hits = retriever.search("hospitals equipment")
    assert hits[0].chunk.page == 3


def test_hits_are_best_first(retriever: SemanticRetriever) -> None:
    scores = [hit.score for hit in retriever.search("schools hospitals", k=3)]
    assert scores == sorted(scores, reverse=True)


def test_explanation_shows_similarity(retriever: SemanticRetriever) -> None:
    hit = retriever.search("hospitals equipment")[0]
    assert hit.explanation == f"similarity {hit.score:.2f}"


def test_k_limits(retriever: SemanticRetriever) -> None:
    assert len(retriever.search("budget", k=2)) == 2


def test_index_replaces(retriever: SemanticRetriever, chunks: list[Chunk]) -> None:
    retriever.index(chunks[:1])
    assert [hit.chunk for hit in retriever.search("hospitals", k=5)] == chunks[:1]


@pytest.mark.parametrize("query", ["???", "   ", ""])
def test_empty_query_raises(retriever: SemanticRetriever, query: str) -> None:
    """Review Focus 4: a query with no words would still embed to a vector; refuse it."""
    with pytest.raises(QueryError):
        retriever.search(query)


def test_k_below_one_raises(retriever: SemanticRetriever) -> None:
    with pytest.raises(QueryError):
        retriever.search("schools", k=0)


def test_nothing_indexed() -> None:
    assert SemanticRetriever(FakeEmbedder()).search("schools") == []


def test_indexing_no_chunks() -> None:
    r = SemanticRetriever(FakeEmbedder())
    r.index([])
    assert r.search("schools") == []


def test_chunks_and_store_are_exposed_for_saving(
    retriever: SemanticRetriever, chunks: list[Chunk]
) -> None:
    assert retriever.chunks == tuple(chunks)
    assert len(retriever.store) == 3


def test_from_index_gives_same_results(retriever: SemanticRetriever) -> None:
    rebuilt = SemanticRetriever.from_index(FakeEmbedder(), retriever.store, retriever.chunks)
    assert rebuilt.search("bridges", k=3) == retriever.search("bridges", k=3)


def test_headers_are_embedded_with_each_passage() -> None:
    """Two passages with the same words: the document title (with its year) tells them apart."""
    text = "Security spending rises to protect farmers."
    twins = [
        Chunk("a:p1:c0", "a", text, 0, len(text), 1),
        Chunk("b:p1:c0", "b", text, 0, len(text), 1),
    ]
    r = SemanticRetriever(FakeEmbedder())
    r.index(twins, headers={"a": "2025 Budget", "b": "2026 Budget"})
    assert [hit.chunk.doc_id for hit in r.search("2026 security spending", k=2)] == ["b", "a"]
    assert [hit.chunk.doc_id for hit in r.search("2025 security spending", k=2)] == ["a", "b"]


def test_headers_are_not_part_of_the_result_text() -> None:
    text = "Hospitals will receive new equipment."
    r = SemanticRetriever(FakeEmbedder())
    r.index([Chunk("a:p3:c0", "a", text, 0, len(text), 3)], headers={"a": "2025 Budget"})
    assert r.search("hospitals")[0].chunk.text == text


def test_documents_without_a_header_are_embedded_as_they_are() -> None:
    text = "Hospitals will receive new equipment."
    chunk = Chunk("a:p3:c0", "a", text, 0, len(text), 3)
    plain, other_header = SemanticRetriever(FakeEmbedder()), SemanticRetriever(FakeEmbedder())
    plain.index([chunk])
    other_header.index([chunk], headers={"other": "2025 Budget"})
    assert other_header.search("hospitals")[0].score == plain.search("hospitals")[0].score
