"""Tests for parse_citations and check_answer: every [n] must point to a passage that was sent."""

import pytest

from policy_qa.core.models import Chunk, SearchHit
from policy_qa.generation.answer import check_answer, cited_numbers, parse_citations

TEXTS = [f"Passage number {n}." for n in range(1, 9)]
HITS = [
    SearchHit(Chunk(f"d:p{n}:c0", "d", text, 0, len(text), n), 0.5, "")
    for n, text in enumerate(TEXTS, start=1)
]


@pytest.mark.parametrize(
    ("text", "numbers"),
    [("A [1].", [1]), ("A [1][3].", [1, 3]), ("A [1, 3].", [1, 3]), ("A [2] and B [12].", [2, 12])],
)
def test_single_and_grouped_markers(text: str, numbers: list[int]) -> None:
    assert cited_numbers(text) == numbers


def test_first_appearance_order_and_no_duplicates() -> None:
    citations = parse_citations("X [3]. Y [1][3]. Z [1].", HITS)
    assert [c.number for c in citations] == [3, 1]


def test_citation_quote_is_the_passage() -> None:
    (citation,) = parse_citations("X [4].", HITS)
    assert (citation.doc_id, citation.page, citation.quote) == ("d", 4, "Passage number 4.")


def test_bracketed_year_is_not_a_citation() -> None:
    """Review Focus 1: [2025] is a year, not citation 2025."""
    answer = check_answer("q", "In the [2025] budget, security got more [1].", HITS)
    assert answer.status == "answered"
    assert [c.number for c in answer.citations] == [1]


def test_out_of_range_is_unverified() -> None:
    assert check_answer("q", "Figure [9].", HITS).status == "unverified"
    assert check_answer("q", "Figure [0].", HITS).status == "unverified"


def test_no_citation_is_unverified() -> None:
    answer = check_answer("q", "Security got 6.11 trillion naira.", HITS)
    assert (answer.status, answer.citations) == ("unverified", ())


@pytest.mark.parametrize(
    "text",
    [
        "Not found in the provided documents.",
        "not found in the provided documents",
        "   Not found in the provided documents.  ",
    ],
)
def test_not_found_exact_and_variants(text: str) -> None:
    answer = check_answer("q", text, HITS)
    assert (answer.status, answer.citations) == ("not_found", ())


def test_not_found_followed_by_more_is_still_not_found() -> None:
    """Review Focus 2: no wrong-year figure slips through after the not-found sentence."""
    text = "Not found in the provided documents. However, the 2026 figure is 5.41 trillion [2]."
    assert check_answer("q", text, HITS).status == "not_found"


def test_answered_keeps_question_text_and_hits() -> None:
    answer = check_answer("How much?", "  It is 6.11 trillion [1].  ", HITS)
    assert answer.status == "answered"
    assert (answer.question, answer.text, answer.hits) == (
        "How much?",
        "It is 6.11 trillion [1].",
        tuple(HITS),
    )
