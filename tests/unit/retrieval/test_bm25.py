"""Tests for BM25Retriever: keyword search where rare words count more.

Three tiny passages (stopwords like "for" and "and" are ignored):
    c1 "budget for schools"                 -> budget, schools          (2 words)
    c2 "schools and schools and teachers"   -> schools, schools, teachers (3 words)
    c3 "roads budget"                       -> roads, budget            (2 words)
"budget" and "schools" are each in 2 of 3 passages; "teachers" and "roads" in only 1.
"""

import math

import pytest

from policy_qa.core.exceptions import QueryError
from policy_qa.core.interfaces import Retriever
from policy_qa.core.models import Chunk
from policy_qa.retrieval.bm25 import BM25Retriever

TEXTS = ["budget for schools", "schools and schools and teachers", "roads budget"]
CHUNKS = [Chunk(f"d:p1:c{i}", "d", text, 0, len(text), 1) for i, text in enumerate(TEXTS)]


@pytest.fixture
def bm25() -> BM25Retriever:
    r = BM25Retriever()
    r.index(CHUNKS)
    return r


def ids(hits: list) -> list[str]:  # type: ignore[type-arg]
    return [h.chunk.chunk_id for h in hits]


def test_is_a_retriever() -> None:
    assert isinstance(BM25Retriever(), Retriever)


def test_rare_word_counts_more(bm25: BM25Retriever) -> None:
    """ "teachers" (in 1 passage) outweighs "budget" (in 2), so c1 loses to c2."""
    assert ids(bm25.search("teachers budget", k=3))[0] == "d:p1:c1"


def test_term_frequency_helps_but_saturates(bm25: BM25Retriever) -> None:
    hits = bm25.search("schools", k=2)
    assert ids(hits) == ["d:p1:c1", "d:p1:c0"]
    assert hits[0].score < 2 * hits[1].score  # saying "schools" twice doesn't double the score


def test_score_matches_the_formula() -> None:
    """One passage "teachers teachers", query "teachers": N = 1, df = 1, tf = 2, len = avg = 2."""
    r = BM25Retriever()
    r.index([Chunk("x:p1:c0", "x", "teachers teachers", 0, 17, 1)])
    idf = math.log(1 + (1 - 1 + 0.5) / (1 + 0.5))
    expected = idf * 2 * (1.5 + 1) / (2 + 1.5 * (1 - 0.75 + 0.75 * 2 / 2))
    assert r.search("teachers")[0].score == pytest.approx(expected)


def test_stopwords_ignored_unless_all_stopwords(bm25: BM25Retriever) -> None:
    assert ids(bm25.search("and the roads", k=3)) == ["d:p1:c2"]  # "and", "the" ignored
    assert ids(bm25.search("and", k=3)) == ["d:p1:c1"]  # only stopwords: they count


def test_unknown_word_gives_empty(bm25: BM25Retriever) -> None:
    """Review Focus 1: no error, just no keyword matches."""
    assert bm25.search("submarines") == []


def test_explanation_lists_matched_terms(bm25: BM25Retriever) -> None:
    assert bm25.search("teachers schools")[0].explanation == "bm25 matched: teachers, schools"


def test_k_limits(bm25: BM25Retriever) -> None:
    assert len(bm25.search("budget schools", k=1)) == 1


def test_k_below_one_raises(bm25: BM25Retriever) -> None:
    with pytest.raises(QueryError):
        bm25.search("budget", k=0)


@pytest.mark.parametrize("query", ["???", "   "])
def test_empty_query_raises(bm25: BM25Retriever, query: str) -> None:
    with pytest.raises(QueryError):
        bm25.search(query)


def test_nothing_indexed() -> None:
    assert BM25Retriever().search("budget") == []


def test_index_replaces(bm25: BM25Retriever) -> None:
    bm25.index(CHUNKS[2:])
    assert ids(bm25.search("budget schools", k=5)) == ["d:p1:c2"]
