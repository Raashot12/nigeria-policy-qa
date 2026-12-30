"""Score written answers on the golden questions (Stage 3 part 2, design section 7).

For each answerable question:
- **correct:** the answer has status "answered" and contains the expected answer;
- **cited the right place:** an answered answer cites the golden document and page (or an
  ``also`` place).

Also counted: answerable questions answered "not found" (it gave up wrongly) or "unverified"
(citations didn't check out), and unanswerable questions correctly answered "not found".

``evaluate_answers`` calls the real model once per question that passes the similarity threshold,
so the command asks first; ``model_calls_needed`` and ``threshold_report`` only search (free).
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from policy_qa import pipeline
from policy_qa.config import Settings
from policy_qa.core.exceptions import QueryError
from policy_qa.core.models import Answer
from policy_qa.evaluation.dataset import (
    GoldenQuestion,
    NotFoundQuestion,
    load_golden,
    load_not_found,
)
from policy_qa.ingest.corpus import load_sources
from policy_qa.text.stats import tokenize


def _normal(text: str) -> str:
    """Lower case, no commas, the naira sign read as N, single spaces."""
    return " ".join(text.lower().replace(",", "").replace("\u20a6", "n").split())


def contains_answer(text: str, expected: str) -> bool:
    """True when ``text`` contains any of the ``|``-separated wordings of ``expected``."""
    wordings = [_normal(w) for w in expected.split("|") if _normal(w)]
    return any(wording in _normal(text) for wording in wordings)


@dataclass(frozen=True)
class AnswerDetail:
    """One question that didn't go right, and what came back."""

    question_id: str
    question: str
    kind: str  # "wrong", "wrongly not found", "unverified", "answered an unanswerable question"
    answer: Answer


@dataclass(frozen=True)
class AnswerReport:
    answerable: int
    correct: int
    cited_right_place: int
    answered: int
    wrongly_not_found: int
    unverified: int
    unanswerable: int
    correct_not_found: int
    details: list[AnswerDetail] = field(default_factory=list)

    @property
    def answer_correctness(self) -> float:
        return self.correct / self.answerable if self.answerable else 0.0

    @property
    def citation_accuracy(self) -> float:
        return self.cited_right_place / self.answered if self.answered else 0.0


def _cites_right_place(answer: Answer, question: GoldenQuestion) -> bool:
    places = ((question.doc_id, question.pages), *question.also)
    return any(
        citation.doc_id == doc_id and citation.page in pages
        for citation in answer.citations
        for doc_id, pages in places
    )


def run_answer_eval(
    ask: Callable[[str], Answer],
    questions: Sequence[GoldenQuestion],
    not_found: Sequence[NotFoundQuestion],
) -> AnswerReport:
    """Ask every question with ``ask`` and score the answers."""
    correct = cited = answered = wrongly_not_found = unverified = correct_not_found = 0
    details: list[AnswerDetail] = []
    for q in questions:
        answer = ask(q.question)
        if answer.status == "answered":
            answered += 1
            cited += _cites_right_place(answer, q)
            if contains_answer(answer.text, q.answer):
                correct += 1
            else:
                details.append(AnswerDetail(q.id, q.question, "wrong", answer))
        elif answer.status == "not_found":
            wrongly_not_found += 1
            details.append(AnswerDetail(q.id, q.question, "wrongly not found", answer))
        else:
            unverified += 1
            details.append(AnswerDetail(q.id, q.question, "unverified", answer))
    for n in not_found:
        answer = ask(n.question)
        if answer.status == "not_found":
            correct_not_found += 1
        else:
            details.append(
                AnswerDetail(n.id, n.question, "answered an unanswerable question", answer)
            )
    return AnswerReport(
        answerable=len(questions),
        correct=correct,
        cited_right_place=cited,
        answered=answered,
        wrongly_not_found=wrongly_not_found,
        unverified=unverified,
        unanswerable=len(not_found),
        correct_not_found=correct_not_found,
        details=details,
    )


# --- running it on the real library (used by `policy-qa eval --answers`) ---------------------


def load_questions(
    settings: Settings, split: str
) -> tuple[list[GoldenQuestion], list[NotFoundQuestion]]:
    """The golden and unanswerable questions of ``split`` ("dev" or "test")."""
    if split not in ("dev", "test"):
        raise QueryError(f"split must be dev or test, not {split!r}")
    sources = load_sources(settings.corpus_dir / pipeline.SOURCES_FILE)
    golden = [q for q in load_golden(settings.golden_path, sources) if q.split == split]
    not_found = [q for q in load_not_found(settings.not_found_path) if q.split == split]
    return golden, not_found


@dataclass(frozen=True)
class ThresholdReport:
    """Best-passage similarity for each question, and the threshold it suggests."""

    answerable: list[tuple[str, float]]
    unanswerable: list[tuple[str, float]]

    @property
    def suggested(self) -> float:
        """The lowest best score of an answerable question, rounded down to 2 decimals."""
        if not self.answerable:
            return 0.0
        return math.floor(min(score for _, score in self.answerable) * 100) / 100


def threshold_report(settings: Settings, split: str = "dev") -> ThresholdReport:
    """Search each question and record its best score. No model calls."""
    golden, not_found = load_questions(settings, split)
    semantic = pipeline.load_index(settings).semantic

    def best(question: str) -> float:
        hits = semantic.search(question, k=1) if tokenize(question) else []
        return hits[0].score if hits else 0.0

    return ThresholdReport(
        answerable=[(q.id, best(q.question)) for q in golden],
        unanswerable=[(q.id, best(q.question)) for q in not_found],
    )


def model_calls_needed(settings: Settings, split: str) -> int:
    """How many questions pass the threshold, so would call the model. No model calls."""
    report = threshold_report(settings, split)
    scores = [score for _, score in report.answerable + report.unanswerable]
    return sum(score >= settings.answer_min_similarity for score in scores)


def evaluate_answers(settings: Settings, split: str) -> AnswerReport:
    """Ask every question of ``split`` for real (this calls the model) and score the answers."""
    golden, not_found = load_questions(settings, split)
    return run_answer_eval(lambda question: pipeline.ask(question, settings), golden, not_found)
