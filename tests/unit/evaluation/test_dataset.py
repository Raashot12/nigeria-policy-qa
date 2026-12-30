"""Tests for load_golden: reading and checking the golden question set (JSON Lines)."""

import json
from pathlib import Path

import pytest

from policy_qa.core.exceptions import DataValidationError
from policy_qa.evaluation.dataset import GoldenQuestion, load_golden
from policy_qa.ingest.corpus import SourceEntry, load_sources

GOOD = {
    "id": "q1",
    "question": "money for schools",
    "doc_id": "sample_report",
    "pages": [1],
    "evidence": "allocates more money to schools",
    "split": "dev",
}


@pytest.fixture
def sources(fixture_corpus_dir: Path) -> list[SourceEntry]:
    return load_sources(fixture_corpus_dir / "sources.csv")


def write(tmp_path: Path, *entries: object) -> Path:
    p = tmp_path / "golden.jsonl"
    lines = [e if isinstance(e, str) else json.dumps(e) for e in entries]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def test_loads_the_fixture(golden_sample_path: Path, sources: list[SourceEntry]) -> None:
    questions = load_golden(golden_sample_path, sources)
    assert [q.id for q in questions] == ["q1", "q2", "q3", "q4"]
    assert questions[0] == GoldenQuestion(
        id="q1",
        question="money for schools",
        doc_id="sample_report",
        pages=(1,),
        evidence="allocates more money to schools",
        split="dev",
    )
    assert [q.split for q in questions] == ["dev", "dev", "test", "dev"]


def test_blank_lines_are_ignored(tmp_path: Path, sources: list[SourceEntry]) -> None:
    assert len(load_golden(write(tmp_path, GOOD, ""), sources)) == 1


def test_missing_file(tmp_path: Path, sources: list[SourceEntry]) -> None:
    with pytest.raises(DataValidationError, match="not found"):
        load_golden(tmp_path / "nope.jsonl", sources)


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ("{not json", "not valid JSON"),
        ({k: v for k, v in GOOD.items() if k != "evidence"}, "missing field.*evidence"),
        ({**GOOD, "doc_id": "nope"}, "unknown doc_id nope"),
        ({**GOOD, "pages": []}, "pages"),
        ({**GOOD, "pages": [0]}, "page 0"),
        ({**GOOD, "pages": [5]}, "page 5.*4 pages"),
        ({**GOOD, "pages": ["1"]}, "pages"),
        ({**GOOD, "split": "train"}, "split"),
        ({**GOOD, "question": "  "}, "question"),
    ],
)
def test_bad_entries_name_the_problem_and_line(
    tmp_path: Path, sources: list[SourceEntry], bad: object, message: str
) -> None:
    with pytest.raises(DataValidationError, match=rf"line 2: .*{message}"):
        load_golden(write(tmp_path, {**GOOD, "id": "q0"}, bad), sources)


def test_repeated_id(tmp_path: Path, sources: list[SourceEntry]) -> None:
    with pytest.raises(DataValidationError, match="line 2: duplicate id q1"):
        load_golden(write(tmp_path, GOOD, GOOD), sources)


def test_web_page_has_only_page_1(tmp_path: Path, sources: list[SourceEntry]) -> None:
    entry = {**GOOD, "doc_id": "sample_speech", "pages": [2]}
    with pytest.raises(DataValidationError, match="page 2"):
        load_golden(write(tmp_path, entry), sources)


def test_empty_file(tmp_path: Path, sources: list[SourceEntry]) -> None:
    with pytest.raises(DataValidationError, match="no questions"):
        load_golden(write(tmp_path, ""), sources)


def test_an_answer_can_also_be_in_another_document(
    tmp_path: Path, sources: list[SourceEntry]
) -> None:
    entry = {**GOOD, "also": [{"doc_id": "sample_speech", "pages": [1]}]}
    (question,) = load_golden(write(tmp_path, entry), sources)
    assert question.also == (("sample_speech", (1,)),)


def test_also_is_optional(tmp_path: Path, sources: list[SourceEntry]) -> None:
    assert load_golden(write(tmp_path, GOOD), sources)[0].also == ()


@pytest.mark.parametrize(
    ("also", "message"),
    [
        ([{"doc_id": "nope", "pages": [1]}], "unknown doc_id nope"),
        ([{"doc_id": "sample_speech", "pages": [2]}], "page 2"),
        ([{"doc_id": "sample_speech"}], "also"),
        ({"doc_id": "sample_speech", "pages": [1]}, "also"),
    ],
)
def test_bad_also_entries(
    tmp_path: Path, sources: list[SourceEntry], also: object, message: str
) -> None:
    with pytest.raises(DataValidationError, match=rf"line 1: .*{message}"):
        load_golden(write(tmp_path, {**GOOD, "also": also}), sources)


# --- part 2: expected answers and unanswerable questions ---------------------------------------


def test_answer_field_is_read(tmp_path: Path, sources: list[SourceEntry]) -> None:
    (question,) = load_golden(write(tmp_path, {**GOOD, "answer": "6.11 trillion"}), sources)
    assert question.answer == "6.11 trillion"


def test_answer_is_optional(tmp_path: Path, sources: list[SourceEntry]) -> None:
    assert load_golden(write(tmp_path, GOOD), sources)[0].answer == ""


def write_not_found(tmp_path: Path, *entries: object) -> Path:
    p = tmp_path / "not_found.jsonl"
    lines = [e if isinstance(e, str) else json.dumps(e) for e in entries]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


NF = {"id": "n01", "question": "What is the 2027 police budget?", "split": "dev"}


def test_load_not_found(tmp_path: Path) -> None:
    from policy_qa.evaluation.dataset import NotFoundQuestion, load_not_found

    loaded = load_not_found(write_not_found(tmp_path, NF, {**NF, "id": "n02", "split": "test"}))
    assert loaded[0] == NotFoundQuestion("n01", "What is the 2027 police budget?", "dev")
    assert [q.split for q in loaded] == ["dev", "test"]


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ({k: v for k, v in NF.items() if k != "question"}, "missing field.*question"),
        ({**NF, "split": "train"}, "split"),
        ({**NF, "id": "q01"}, "id must start with n"),
        ("{not json", "not valid JSON"),
    ],
)
def test_bad_not_found_entries(tmp_path: Path, bad: object, message: str) -> None:
    from policy_qa.evaluation.dataset import load_not_found

    with pytest.raises(DataValidationError, match=rf"line 1: .*{message}"):
        load_not_found(write_not_found(tmp_path, bad))


def test_not_found_duplicate_id(tmp_path: Path) -> None:
    from policy_qa.evaluation.dataset import load_not_found

    with pytest.raises(DataValidationError, match="line 2: duplicate id n01"):
        load_not_found(write_not_found(tmp_path, NF, NF))
