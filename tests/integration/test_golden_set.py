"""The real golden question set must load and meet the rules in design section 8."""

from collections import Counter
from pathlib import Path

import pytest

from policy_qa.evaluation.dataset import GoldenQuestion, load_golden
from policy_qa.ingest.corpus import load_sources

ROOT = Path(__file__).parents[2]


@pytest.fixture(scope="module")
def questions() -> list[GoldenQuestion]:
    sources = load_sources(ROOT / "data" / "corpus" / "sources.csv")
    return load_golden(ROOT / "data" / "eval" / "golden_qa.jsonl", sources)


def test_at_least_30_questions(questions: list[GoldenQuestion]) -> None:
    assert len(questions) >= 30


def test_every_document_has_at_least_3(questions: list[GoldenQuestion]) -> None:
    sources = load_sources(ROOT / "data" / "corpus" / "sources.csv")
    per_document = Counter(q.doc_id for q in questions)
    assert {entry.doc_id: per_document[entry.doc_id] >= 3 for entry in sources} == {
        entry.doc_id: True for entry in sources
    }


def test_about_a_third_are_kept_back(questions: list[GoldenQuestion]) -> None:
    share = sum(q.split == "test" for q in questions) / len(questions)
    assert 0.30 <= share <= 0.40
