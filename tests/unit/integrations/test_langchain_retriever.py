"""Tests for LangChainRetriever: LangChain's hybrid search behind our Retriever protocol."""

import pytest

pytest.importorskip("langchain_core")

from langchain_core.vectorstores import InMemoryVectorStore

from policy_qa.core.exceptions import QueryError
from policy_qa.core.interfaces import Retriever
from policy_qa.core.models import Chunk
from policy_qa.integrations.langchain.retriever import LangChainRetriever
from tests.fakes import FakeLangChainEmbeddings

TEXTS = {
    1: "Schools get more money.",
    3: "Hospitals get new equipment.",
    4: "Bridges get repaired.",
}
CHUNKS = [Chunk(f"d:p{p}:lc0", "d", text, 0, len(text), p) for p, text in TEXTS.items()]


@pytest.fixture
def retriever() -> LangChainRetriever:
    r = LangChainRetriever(InMemoryVectorStore(FakeLangChainEmbeddings()))
    r.index(CHUNKS)
    return r


def test_is_a_retriever(retriever: LangChainRetriever) -> None:
    assert isinstance(retriever, Retriever)


def test_ensemble_returns_our_hits_with_pages(retriever: LangChainRetriever) -> None:
    hits = retriever.search("hospitals equipment", k=2)
    assert len(hits) == 2
    assert hits[0].chunk == CHUNKS[1]
    assert hits[0].explanation == "langchain ensemble #1"
    assert hits[0].score > hits[1].score


def test_same_text_on_two_pages_keeps_both_pages() -> None:
    """LangChain merges passages with equal text by default: that would lose a citable page."""
    twins = [Chunk(f"d:p{p}:lc0", "d", "Same words here.", 0, 16, p) for p in (16, 34)]
    r = LangChainRetriever(InMemoryVectorStore(FakeLangChainEmbeddings()))
    r.index(twins)
    assert {hit.chunk.page for hit in r.search("same words", k=5)} == {16, 34}


def test_nothing_indexed() -> None:
    assert LangChainRetriever(InMemoryVectorStore(FakeLangChainEmbeddings())).search("x") == []


@pytest.mark.parametrize(("query", "k"), [("???", 5), ("   ", 5), ("schools", 0)])
def test_bad_requests_raise(retriever: LangChainRetriever, query: str, k: int) -> None:
    with pytest.raises(QueryError):
        retriever.search(query, k=k)
