"""Tests for scoring written answers: correctness, citations, and "not found" behaviour."""

import pytest

from policy_qa.core.models import Answer, Chunk, Citation, SearchHit
from policy_qa.evaluation.answers import contains_answer, run_answer_eval
from policy_qa.evaluation.dataset import GoldenQuestion, NotFoundQuestion


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Security got N6.11 Trillion [1].", "6.11 trillion"),
        ("The range is N1,514.38/US$ [2].", "1514.38"),
        ("It sets aside \u20a63.5 trillion [1].", "N3.5 trillion"),
        ("It was\n  renamed   Stamp Duty [1].", "renamed stamp duty"),
        ("Due by November 27, 2024 [1].", "27th November|27 November|November 27"),
    ],
)
def test_contains_answer_matches(text: str, expected: str) -> None:
    assert contains_answer(text, expected)


@pytest.mark.parametrize(
    ("text", "expected"),
    [("Security got 5.41 trillion [1].", "6.11 trillion"), ("Anything [1].", "")],
)
def test_contains_answer_rejects(text: str, expected: str) -> None:
    assert not contains_answer(text, expected)


def golden(qid: str, page: int, answer: str, also: tuple = ()) -> GoldenQuestion:  # type: ignore[type-arg]
    return GoldenQuestion(
        qid, f"question {qid}", "d", (page,), "e", "dev", also=also, answer=answer
    )


def answered(text: str, *places: tuple[str, int]) -> Answer:
    citations = tuple(Citation(n, doc, page, "q") for n, (doc, page) in enumerate(places, 1))
    hit = SearchHit(Chunk("d:p1:c0", "d", "t", 0, 1, 1), 0.5, "")
    return Answer("q", text, citations, (hit,), "answered")


def status(kind: str) -> Answer:
    return Answer("q", "x", (), (), kind)  # type: ignore[arg-type]


QUESTIONS = [
    golden("q1", 3, "6.11 trillion"),  # right answer, right page
    golden("q2", 4, "5.41 trillion"),  # right answer, cited the wrong page
    golden("q3", 5, "16.5%"),  # wrong answer
    golden("q4", 6, "2.12", also=(("other", (9,)),)),  # right, cited the "also" place
    golden("q5", 7, "x"),  # said not found
    golden("q6", 8, "x"),  # unverified
]
NOT_FOUND = [
    NotFoundQuestion("n1", "unanswerable one", "dev"),
    NotFoundQuestion("n2", "two", "dev"),
]
REPLIES = {
    "question q1": answered("It is 6.11 trillion [1].", ("d", 3)),
    "question q2": answered("It is 5.41 trillion [1].", ("d", 2)),
    "question q3": answered("It is 12% [1].", ("d", 5)),
    "question q4": answered("It is 2.12 mbpd [1].", ("other", 9)),
    "question q5": status("not_found"),
    "question q6": status("unverified"),
    "unanswerable one": status("not_found"),
    "two": answered("Made up [1].", ("d", 1)),
}


def test_scores() -> None:
    report = run_answer_eval(REPLIES.__getitem__, QUESTIONS, NOT_FOUND)
    assert (report.answerable, report.correct, report.cited_right_place) == (6, 3, 3)
    assert (report.wrongly_not_found, report.unverified) == (1, 1)
    assert report.answer_correctness == pytest.approx(3 / 6)
    assert report.citation_accuracy == pytest.approx(3 / 4)  # of the 4 answered
    assert (report.unanswerable, report.correct_not_found) == (2, 1)


def test_details_list_every_problem() -> None:
    report = run_answer_eval(REPLIES.__getitem__, QUESTIONS, NOT_FOUND)
    assert [(d.question_id, d.kind) for d in report.details] == [
        ("q3", "wrong"),
        ("q5", "wrongly not found"),
        ("q6", "unverified"),
        ("n2", "answered an unanswerable question"),
    ]


def test_nothing_answered_scores_zero_without_dividing_by_zero() -> None:
    report = run_answer_eval(lambda q: status("not_found"), QUESTIONS[:2], [])
    assert (report.answer_correctness, report.citation_accuracy) == (0.0, 0.0)
    assert report.unanswerable == 0
