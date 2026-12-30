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
    answer = check_answer("What about 2025?", "In the [2025] budget, security got more [1].", HITS)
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
    answer = check_answer("How much?", "  It is passage number 1 [1].  ", HITS)
    assert answer.status == "answered"
    assert (answer.question, answer.text, answer.hits) == (
        "How much?",
        "It is passage number 1 [1].",
        tuple(HITS),
    )


# --- the figure check (after the final review): every number must be in a cited passage --------

FIGURES = [
    SearchHit(
        Chunk("m:p32:c0", "m", "A benchmark price of US$75 per barrel for 2025.", 0, 1, 32), 0.7, ""
    ),
    SearchHit(
        Chunk("m:p58:c0", "m", "The rate stays within N1514.38/US$ in 2026.", 0, 1, 58), 0.6, ""
    ),
    SearchHit(
        Chunk("c:p27:c0", "c", "Submit by Wednesday 27th November, 2024.", 0, 1, 27), 0.5, ""
    ),
]
TITLES = {"m": "2025-2027 MTEF", "c": "FGN 2025 Budget Call Circular"}


def figures(text: str, question: str = "q") -> str:
    return check_answer(question, text, FIGURES, titles=TITLES).status


def test_every_number_in_a_cited_passage_is_answered() -> None:
    assert figures("The 2025 benchmark is US$75.00 per barrel [1].") == "answered"


def test_a_number_in_no_cited_passage_is_unverified() -> None:
    assert figures("The benchmark is US$75 per barrel, up 20% [1].") == "unverified"


def test_a_number_only_in_an_uncited_passage_is_unverified() -> None:
    """N1514.38 is in passage 2, but the answer cites only passage 1."""
    assert figures("It is US$75 per barrel, and the rate is N1,514.38 [1].") == "unverified"


def test_formatting_differences_still_match() -> None:
    assert figures("The rate is N1,514.38 per dollar [2].") == "answered"
    assert figures("Submit by 27 November 2024 [3].") == "answered"  # "27th" in the passage


def test_years_from_the_cited_title_and_the_question_are_allowed() -> None:
    assert figures("The 2025-2027 MTEF gives US$75 [1].") == "answered"
    assert figures("For 2025, US$75 [1].", question="What price for 2025?") == "answered"


def test_citation_numbers_are_not_figures() -> None:
    assert figures("It is US$75 [1].") == "answered"


def test_without_titles_the_check_still_runs() -> None:
    assert check_answer("q", "It is US$75 [1], up 20%.", FIGURES).status == "unverified"
