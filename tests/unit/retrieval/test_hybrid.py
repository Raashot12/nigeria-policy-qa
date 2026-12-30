"""Tests for HybridRetriever: reciprocal rank fusion of several rankings."""

from collections.abc import Sequence

import pytest

from policy_qa.core.exceptions import QueryError
from policy_qa.core.interfaces import Retriever
from policy_qa.core.models import Chunk, SearchHit
from policy_qa.retrieval.bm25 import BM25Retriever
from policy_qa.retrieval.hybrid import HybridRetriever
from policy_qa.retrieval.semantic import SemanticRetriever
from tests.fakes import FakeEmbedder


def chunk(name: str) -> Chunk:
    return Chunk(f"d:p1:{name}", "d", name, 0, len(name), 1)


class Fixed:
    """A retriever that returns the same ranking every time, and remembers what it was given."""

    def __init__(self, *names: str, error: Exception | None = None) -> None:
        self.ranking = [chunk(n) for n in names]
        self.error = error
        self.indexed: list[Chunk] = []
        self.asked_k: list[int] = []

    def index(self, chunks: Sequence[Chunk]) -> None:
        self.indexed = list(chunks)

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        self.asked_k.append(k)
        if self.error:
            raise self.error
        return [SearchHit(c, 1.0, "") for c in self.ranking[:k]]


def names(hits: list[SearchHit]) -> list[str]:
    return [h.chunk.text for h in hits]


def test_is_a_retriever() -> None:
    assert isinstance(HybridRetriever({"a": Fixed()}), Retriever)


def test_rrf_scores_and_order() -> None:
    hybrid = HybridRetriever({"semantic": Fixed("x", "y", "z"), "bm25": Fixed("y", "w", "x")})
    hits = hybrid.search("q", k=4)
    assert names(hits) == ["y", "x", "w", "z"]
    assert hits[0].score == pytest.approx(1 / 62 + 1 / 61)  # y: semantic #2, bm25 #1
    assert hits[1].score == pytest.approx(1 / 61 + 1 / 63)  # x: semantic #1, bm25 #3


def test_explanation_names_the_ranks() -> None:
    hybrid = HybridRetriever({"semantic": Fixed("x", "y"), "bm25": Fixed("y")})
    assert [h.explanation for h in hybrid.search("q", k=2)] == [
        "semantic #2, bm25 #1",
        "semantic #1",
    ]


def test_found_by_one_only_is_kept_with_one_rank() -> None:
    """Review Focus 3."""
    hits = HybridRetriever({"semantic": Fixed("x"), "bm25": Fixed("w")}).search("q", k=5)
    assert {h.chunk.text: h.explanation for h in hits} == {"x": "semantic #1", "w": "bm25 #1"}


def test_each_passage_once() -> None:
    """Review Focus 5."""
    hits = HybridRetriever({"semantic": Fixed("x", "y"), "bm25": Fixed("x", "y")}).search("q")
    assert names(hits) == ["x", "y"]


def test_ties_keep_first_retriever_order() -> None:
    hits = HybridRetriever({"semantic": Fixed("x"), "bm25": Fixed("w")}).search("q", k=2)
    assert names(hits) == ["x", "w"]  # both 1/61: semantic's passage first


def test_asks_each_child_for_depth_results() -> None:
    a, b = Fixed("x"), Fixed("w")
    HybridRetriever({"a": a, "b": b}, depth=100).search("q", k=3)
    assert (a.asked_k, b.asked_k) == ([100], [100])


def test_k_limits() -> None:
    assert len(HybridRetriever({"a": Fixed("x", "y", "z")}).search("q", k=2)) == 2


def test_k_below_one_raises() -> None:
    with pytest.raises(QueryError):
        HybridRetriever({"a": Fixed("x")}).search("q", k=0)


def test_child_query_error_propagates() -> None:
    hybrid = HybridRetriever({"a": Fixed("x"), "b": Fixed(error=QueryError("no words"))})
    with pytest.raises(QueryError, match="no words"):
        hybrid.search("???")


def test_index_reaches_every_child() -> None:
    a, b = Fixed(), Fixed()
    HybridRetriever({"a": a, "b": b}).index([chunk("x")])
    assert a.indexed == b.indexed == [chunk("x")]


def test_semantic_plus_bm25_when_bm25_finds_nothing() -> None:
    """Review Focus 1: no keyword match, so the semantic ranking alone decides."""
    chunks = [chunk("schools money"), chunk("road bridges")]
    semantic, bm25 = SemanticRetriever(FakeEmbedder()), BM25Retriever()
    hybrid = HybridRetriever({"semantic": semantic, "bm25": bm25})
    hybrid.index(chunks)
    hits = hybrid.search("schooling funds", k=2)
    assert len(hits) == 2 and all(h.explanation.startswith("semantic #") for h in hits)
