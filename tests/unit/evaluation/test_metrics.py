"""Tests for the search scores: recall@k and MRR (mean reciprocal rank).

A hit is right only when BOTH the document and the page match the golden question.
"""

import pytest

from policy_qa.core.exceptions import QueryError
from policy_qa.core.models import Chunk, SearchHit
from policy_qa.evaluation.dataset import GoldenQuestion
from policy_qa.evaluation.metrics import (
    first_correct_rank,
    is_correct,
    mrr,
    recall_at_k,
    reciprocal_rank,
)

QUESTION = GoldenQuestion("q1", "money for schools", "report", (4,), "schools", "dev")


def hit(doc_id: str, page: int) -> SearchHit:
    return SearchHit(Chunk(f"{doc_id}:p{page}:c0", doc_id, "text", 0, 4, page), 0.5, "")


def test_right_document_and_page_is_correct() -> None:
    assert is_correct(hit("report", 4), QUESTION)


@pytest.mark.parametrize(("doc_id", "page"), [("report", 5), ("speech", 4)])
def test_wrong_page_or_wrong_document_is_wrong(doc_id: str, page: int) -> None:
    assert not is_correct(hit(doc_id, page), QUESTION)


def test_a_question_can_accept_two_pages() -> None:
    two_pages = GoldenQuestion("q2", "x", "report", (4, 7), "x", "dev")
    assert is_correct(hit("report", 7), two_pages)


def test_first_correct_rank_at_the_top() -> None:
    assert first_correct_rank([hit("report", 4), hit("report", 1)], QUESTION) == 1


def test_first_correct_rank_further_down() -> None:
    hits = [hit("report", 1), hit("speech", 4), hit("report", 4), hit("report", 4)]
    assert first_correct_rank(hits, QUESTION) == 3


@pytest.mark.parametrize("hits", [[], [hit("report", 1), hit("speech", 4)]])
def test_no_correct_hit_gives_none(hits: list[SearchHit]) -> None:
    assert first_correct_rank(hits, QUESTION) is None


def test_recall_at_k() -> None:
    """Ranks 1 and 3 are within the top 5; None and 6 are not: 2 of 4."""
    assert recall_at_k([1, 3, None, 6], k=5) == 0.5


def test_reciprocal_rank() -> None:
    assert reciprocal_rank(1) == 1.0
    assert reciprocal_rank(4) == 0.25
    assert reciprocal_rank(None) == 0.0
    assert reciprocal_rank(11) == 0.0  # beyond the default cutoff of 10
    assert reciprocal_rank(11, cutoff=20) == pytest.approx(1 / 11)


def test_mrr() -> None:
    """(1 + 1/2 + 0 + 0) / 4: the miss and the rank beyond 10 both count as 0."""
    assert mrr([1, 2, None, 20]) == 0.375


@pytest.mark.parametrize("score", [lambda ranks: recall_at_k(ranks, k=5), mrr])
def test_no_questions_is_an_error(score: object) -> None:
    with pytest.raises(QueryError, match="no questions to score"):
        score([])  # type: ignore[operator]


def test_an_answer_accepted_in_another_document_is_correct() -> None:
    also = GoldenQuestion("q3", "x", "report", (4,), "x", "test", also=(("speech", (2,)),))
    assert is_correct(hit("speech", 2), also)
    assert not is_correct(hit("speech", 3), also)
    assert first_correct_rank([hit("other", 1), hit("speech", 2)], also) == 2
