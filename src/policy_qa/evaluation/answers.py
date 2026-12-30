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

import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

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

HYPHENS = str.maketrans({c: "-" for c in "\u2010\u2011\u2012\u2013\u2014"})


def _normal(text: str) -> str:
    """Lower case, no commas, the naira sign read as N, one kind of hyphen, "per cent" and
    "percent" read as %, single spaces."""
    text = text.lower().translate(HYPHENS).replace(",", "").replace("\u20a6", "n")
    text = re.sub(r"\s*(?:per\s*cent|percent)\b|\s+%", "%", text)
    return " ".join(text.split())


def _found(wording: str, text: str) -> bool:
    """``wording`` in ``text`` as a whole word or number: "1.84" is not found in "11.84" or
    "1.845", "$75" not in "$750", "mou" not in "amount"."""
    # A number may follow a currency letter ("n6.11" for N6.11) but not another digit; a word
    # may not continue into letters or digits.
    pattern = re.escape(wording)
    if wording[0].isdigit():
        pattern = r"(?<![0-9.])" + pattern
    elif wording[0].isalpha():
        pattern = r"(?<![a-z0-9])" + pattern
    if wording[-1].isdigit():
        pattern += r"(?![0-9])"
    elif wording[-1].isalpha():
        pattern += r"(?![a-z0-9])"
    return re.search(pattern, text) is not None


def contains_answer(text: str, expected: str) -> bool:
    """True when ``text`` holds the expected answer.

    ``expected`` lists acceptable wordings separated by ``|``. Within one wording, parts joined by
    ``&`` must all be present (for questions whose answer has several parts).
    """
    normal_text = _normal(text)
    for wording in expected.split("|"):
        parts = [_normal(part) for part in wording.split("&")]
        if all(parts) and all(_found(part, normal_text) for part in parts):
            return True
    return False


@dataclass(frozen=True)
class AnswerDetail:
    """One question that didn't go right, and what came back."""

    question_id: str
    question: str
    kind: str  # "wrong", "wrongly not found", "unverified", "answered an unanswerable question"
    answer: Answer


@dataclass(frozen=True)
class AnswerRecord:
    """What came back for one question, saved after every paid run so it can be checked later."""

    question_id: str
    question: str
    status: str
    text: str
    citations: list[dict[str, object]]
    expected: str  # the expected answer ("" for an unanswerable question)
    result: str  # correct, wrong, wrongly not found, unverified, correctly not found, ...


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
    records: list[AnswerRecord] = field(default_factory=list)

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
    records: list[AnswerRecord] = []

    def record(qid: str, question: str, answer: Answer, expected: str, result: str) -> None:
        citations: list[dict[str, object]] = [
            {"number": c.number, "doc_id": c.doc_id, "page": c.page} for c in answer.citations
        ]
        records.append(
            AnswerRecord(qid, question, answer.status, answer.text, citations, expected, result)
        )
        if result not in ("correct", "correctly not found"):
            details.append(AnswerDetail(qid, question, result, answer))

    for q in questions:
        answer = ask(q.question)
        if answer.status == "answered":
            answered += 1
            cited += _cites_right_place(answer, q)
            ok = contains_answer(answer.text, q.answer)
            correct += ok
            record(q.id, q.question, answer, q.answer, "correct" if ok else "wrong")
        elif answer.status == "not_found":
            wrongly_not_found += 1
            record(q.id, q.question, answer, q.answer, "wrongly not found")
        else:
            unverified += 1
            record(q.id, q.question, answer, q.answer, "unverified")
    for n in not_found:
        answer = ask(n.question)
        found = answer.status == "not_found"
        correct_not_found += found
        result = "correctly not found" if found else "answered an unanswerable question"
        record(n.id, n.question, answer, "", result)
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
        records=records,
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
    search = pipeline.best_passage_search(settings)

    def best(question: str) -> float:
        hits = search(question) if tokenize(question) else []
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


# Rough cost of one answer with 8 passages, in US dollars, by model family (from the per-token
# prices: Haiku 5.5 $0.10/$0.50, Opus 5.5 and Sonnet $2-4/$10-20, Fable $8/$40 per million tokens).
COST_PER_CALL_AT_8_PASSAGES = {"haiku": 0.001, "fable": 0.03, "mythos": 0.03}
DEFAULT_COST_PER_CALL_AT_8_PASSAGES = 0.015


def estimated_cost(model: str, passages: int, calls: int) -> float:
    """A rough upper estimate of what ``calls`` answers cost, rounded up to the cent.

    The prompt grows with the number of passages, so the 8-passage rate is scaled by
    ``passages / 8`` (never below it). This is an estimate shown before a paid run, not a bill.
    """
    rate = next(
        (cost for family, cost in COST_PER_CALL_AT_8_PASSAGES.items() if family in model),
        DEFAULT_COST_PER_CALL_AT_8_PASSAGES,
    )
    return math.ceil(calls * rate * max(1.0, passages / 8) * 100 - 1e-9) / 100


def save_records(settings: Settings, split: str, report: AnswerReport) -> Path:
    """Write every answer of a paid run to ``data/eval/runs/<time>-<split>.jsonl`` and return it.

    Each line also records the settings used, so a score can always be traced to its answers.
    """
    runs = settings.data_dir / "eval" / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    path = runs / f"{datetime.now():%Y-%m-%d-%H%M%S}-{split}.jsonl"
    used = {
        "backend": settings.backend,
        # The LangChain version has its own search, so our setting doesn't apply to it.
        "search_method": settings.search_method if settings.backend == "handmade" else "langchain",
        "llm_model": settings.llm_model,
        "llm_effort": settings.llm_effort,
        "answer_passages": settings.answer_passages,
        "answer_min_similarity": settings.answer_min_similarity,
    }
    lines = (
        json.dumps({**asdict(r), "settings": used}, ensure_ascii=False) for r in report.records
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
