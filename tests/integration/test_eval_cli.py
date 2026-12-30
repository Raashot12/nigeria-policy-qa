"""End-to-end tests of `policy-qa eval` on the fixture library and its golden questions."""

import json
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from policy_qa import pipeline
from policy_qa.cli import app
from policy_qa.config import get_settings
from tests.fakes import FakeEmbedder

runner = CliRunner()
HEADER = "Retriever   Questions  recall@5  recall@20    MRR"


@pytest.fixture
def data_dir(
    tmp_path: Path,
    fixture_corpus_dir: Path,
    golden_sample_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Path]:
    (tmp_path / "corpus").mkdir()
    (tmp_path / "eval").mkdir()
    raw = tmp_path / "raw" / "corpus"
    raw.mkdir(parents=True)
    shutil.copy(fixture_corpus_dir / "sources.csv", tmp_path / "corpus" / "sources.csv")
    for name in ("sample_report.pdf", "sample_speech.html"):
        shutil.copy(fixture_corpus_dir / name, raw / name)
    shutil.copy(golden_sample_path, tmp_path / "eval" / "golden_qa.jsonl")
    monkeypatch.setenv("POLICY_QA_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(pipeline, "make_embedder", lambda settings: FakeEmbedder())
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def run(*args: str) -> tuple[int, str]:
    result = runner.invoke(app, list(args))
    return result.exit_code, result.output


def test_eval_both_retrievers_on_dev(data_dir: Path) -> None:
    assert run("index")[0] == 0
    code, output = run("eval")
    assert code == 0, output
    lines = output.splitlines()
    assert lines[0] == HEADER
    assert [line.split()[0] for line in lines[1:3]] == ["keyword", "semantic"]
    for line in lines[1:3]:
        name, questions, recall, recall_20, mrr = line.split()
        assert float(recall_20) >= float(recall)
        assert questions == "3"  # q1, q2, q4 are dev
        assert len(recall.split(".")[1]) == 2 and len(mrr.split(".")[1]) == 2


def test_eval_one_retriever(data_dir: Path) -> None:
    run("index")
    lines = run("eval", "--retriever", "semantic")[1].splitlines()
    assert len(lines) == 2 and lines[1].startswith("semantic")


def test_eval_test_split(data_dir: Path) -> None:
    run("index")
    assert run("eval", "--split", "test")[1].splitlines()[1].split()[1] == "1"


def test_eval_details_list_misses(data_dir: Path) -> None:
    """A question whose expected page is wrong on purpose is always a miss."""
    golden = data_dir / "eval" / "golden_qa.jsonl"
    entry = {
        "id": "q9",
        "question": "money for schools",
        "doc_id": "sample_report",
        "pages": [4],
        "evidence": "x",
        "split": "dev",
    }
    golden.write_text(
        golden.read_text(encoding="utf-8") + json.dumps(entry) + "\n", encoding="utf-8"
    )
    run("index")
    output = run("eval", "--retriever", "keyword", "--details")[1]
    assert "MISS q9: money for schools" in output
    assert "  expected sample_report p4; got sample_report:p1" in output


@pytest.mark.parametrize("args", [["--split", "train"], ["--retriever", "magic"]])
def test_eval_bad_choice(data_dir: Path, args: list[str]) -> None:
    run("index")
    code, output = run("eval", *args)
    assert code == 1 and output.startswith("Error:")


def test_eval_before_index(data_dir: Path) -> None:
    """Review Focus 1."""
    code, output = run("eval")
    assert code == 1 and output.strip() == "Error: no index yet: run policy-qa index"


def test_eval_output_is_ascii(data_dir: Path) -> None:
    run("index")
    assert run("eval", "--details")[1].isascii()


def test_eval_retriever_all_prints_four_rows(data_dir: Path) -> None:
    run("index")
    lines = run("eval", "--retriever", "all")[1].splitlines()
    assert [line.split()[0] for line in lines[1:5]] == ["keyword", "semantic", "bm25", "hybrid"]
