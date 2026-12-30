"""End-to-end tests of `policy-qa eval --answers` with FakeEmbedder and FakeLLM (no cost)."""

import json
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from policy_qa import pipeline
from policy_qa.cli import app
from policy_qa.config import get_settings
from tests.fakes import FakeEmbedder, FakeLLM

runner = CliRunner()
GOLDEN = [
    {
        "id": "q1",
        "question": "hospitals new equipment",
        "doc_id": "sample_report",
        "pages": [3],
        "evidence": "Hospitals will receive new equipment",
        "split": "dev",
        "answer": "new equipment",
    },
    {
        "id": "q2",
        "question": "bridges repaired rainy season",
        "doc_id": "sample_report",
        "pages": [4],
        "evidence": "Bridges will be repaired",
        "split": "dev",
        "answer": "repaired",
    },
]
NOT_FOUND = [{"id": "n1", "question": "Lagos State budget", "split": "dev"}]


@pytest.fixture
def data_dir(
    tmp_path: Path, fixture_corpus_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Path]:
    for sub in ("corpus", "eval", "raw/corpus"):
        (tmp_path / sub).mkdir(parents=True)
    shutil.copy(fixture_corpus_dir / "sources.csv", tmp_path / "corpus" / "sources.csv")
    for name in ("sample_report.pdf", "sample_speech.html"):
        shutil.copy(fixture_corpus_dir / name, tmp_path / "raw" / "corpus" / name)
    (tmp_path / "eval" / "golden_qa.jsonl").write_text(
        "\n".join(json.dumps(q) for q in GOLDEN) + "\n", encoding="utf-8"
    )
    (tmp_path / "eval" / "not_found.jsonl").write_text(
        "\n".join(json.dumps(q) for q in NOT_FOUND) + "\n", encoding="utf-8"
    )
    monkeypatch.setenv("POLICY_QA_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(pipeline, "make_embedder", lambda settings: FakeEmbedder())
    # FakeEmbedder's similarities aren't on MiniLM's scale: these tests are about the plumbing,
    # so the threshold is off unless a test sets it.
    monkeypatch.setenv("POLICY_QA_ANSWER_MIN_SIMILARITY", "0")
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def use_llm(monkeypatch: pytest.MonkeyPatch, llm: FakeLLM) -> FakeLLM:
    monkeypatch.setattr(pipeline, "make_llm", lambda settings: llm)
    return llm


def run(*args: str, stdin: str | None = None) -> tuple[int, str]:
    result = runner.invoke(app, list(args), input=stdin)
    return result.exit_code, result.output


def test_eval_answers_asks_before_calling_the_model(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = use_llm(monkeypatch, FakeLLM("x [1]."))
    run("index")
    code, output = run("eval", "--answers", stdin="n\n")
    assert code == 0
    assert "This will make 3 calls to claude-opus-5-5 (about US$0.12). Continue?" in output
    assert "Cancelled: no model calls were made." in output
    assert llm.prompts == []


def test_eval_answers_with_yes_prints_both_tables(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_llm(monkeypatch, FakeLLM("Not found in the provided documents."))
    run("index")
    code, output = run("eval", "--answers", "--yes")
    assert code == 0, output
    lines = output.splitlines()
    i = lines.index("Answers     Questions  correct  cited right  not found  unverified")
    assert lines[i + 1].split() == ["answers", "2", "0.00", "0.00", "1.00", "0.00"]
    j = lines.index("Unanswerable  Questions  said not found")
    assert lines[j + 1].split() == ["unanswerable", "1", "1.00"]


def test_eval_answers_details_lists_problems(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_llm(monkeypatch, FakeLLM("Something without a citation."))
    run("index")
    output = run("eval", "--answers", "--yes", "--details")[1]
    assert "UNVERIFIED q1: hospitals new equipment" in output
    assert "ANSWERED AN UNANSWERABLE QUESTION n1: Lagos State budget" in output


def test_threshold_report_makes_no_model_calls(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = use_llm(monkeypatch, FakeLLM("x [1]."))
    run("index")
    code, output = run("eval", "--answers", "--threshold-report")
    assert code == 0, output
    assert "q1" in output and "n1" in output and "Suggested threshold:" in output
    assert llm.prompts == []


def test_eval_answers_before_index(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use_llm(monkeypatch, FakeLLM("x [1]."))
    code, output = run("eval", "--answers", "--yes")
    assert code == 1 and output.strip() == "Error: no index yet: run policy-qa index"


def test_eval_answers_output_is_ascii(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use_llm(monkeypatch, FakeLLM("It costs \u20a65 \u201cbillion\u201d [1]."))
    run("index")
    assert run("eval", "--answers", "--yes", "--details")[1].isascii()


def test_paid_runs_save_every_answer(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use_llm(monkeypatch, FakeLLM("Not found in the provided documents."))
    run("index")
    output = run("eval", "--answers", "--yes")[1]
    (saved,) = (data_dir / "eval" / "runs").glob("*-dev.jsonl")
    assert f"Every answer saved to {saved}" in " ".join(output.split())
    records = [json.loads(line) for line in saved.read_text(encoding="utf-8").splitlines()]
    assert [r["question_id"] for r in records] == ["q1", "q2", "n1"]
    assert {"question", "status", "text", "citations", "expected", "result"} <= set(records[0])
    assert records[0]["settings"]["llm_model"] == "claude-opus-5-5"
    assert records[0]["settings"]["search_method"] == "hybrid"  # which search fed the model
    assert "Search method: hybrid" in output


def test_cancelled_runs_save_nothing(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use_llm(monkeypatch, FakeLLM("x [1]."))
    run("index")
    run("eval", "--answers", stdin="n\n")
    assert not (data_dir / "eval" / "runs").exists()
