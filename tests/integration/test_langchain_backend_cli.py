"""End-to-end tests of the LangChain version through the CLI, on the fixture library, with fakes.

Skipped when the optional extra isn't installed.
"""

import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

pytest.importorskip("langchain_core")

from policy_qa import pipeline
from policy_qa.cli import app
from policy_qa.config import get_settings
from policy_qa.integrations.langchain import index as lc_index
from tests.fakes import FakeEmbedder, FakeLangChainEmbeddings


@pytest.fixture
def data_dir(
    tmp_path: Path,
    fixture_corpus_dir: Path,
    golden_sample_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Path]:
    for sub in ("corpus", "eval", "raw/corpus"):
        (tmp_path / sub).mkdir(parents=True)
    shutil.copy(fixture_corpus_dir / "sources.csv", tmp_path / "corpus" / "sources.csv")
    for name in ("sample_report.pdf", "sample_speech.html"):
        shutil.copy(fixture_corpus_dir / name, tmp_path / "raw" / "corpus" / name)
    shutil.copy(golden_sample_path, tmp_path / "eval" / "golden_qa.jsonl")
    monkeypatch.setenv("POLICY_QA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("POLICY_QA_ANSWER_MIN_SIMILARITY", "0")
    monkeypatch.setattr(pipeline, "make_embedder", lambda settings: FakeEmbedder())
    monkeypatch.setattr(lc_index, "make_embeddings", lambda settings: FakeLangChainEmbeddings())
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def run(*args: str, stdin: str | None = None) -> tuple[int, str]:
    result = CliRunner().invoke(app, list(args), input=stdin)
    return result.exit_code, result.output


def rows(output: str) -> list[str]:
    return [line.split()[0] for line in output.splitlines()[1:]]


def test_eval_retriever_langchain_row(data_dir: Path) -> None:
    run("index")
    run("index", "--langchain")
    code, output = run("eval", "--retriever", "langchain")
    assert code == 0, output
    assert rows(output) == ["langchain"]


def test_eval_all_includes_langchain_only_once_its_index_exists(data_dir: Path) -> None:
    run("index")
    handmade = ["keyword", "semantic", "bm25", "hybrid"]
    assert rows(run("eval", "--retriever", "all")[1]) == handmade
    run("index", "--langchain")
    assert rows(run("eval", "--retriever", "all")[1]) == [*handmade, "langchain"]


def test_find_method_langchain(data_dir: Path) -> None:
    run("index")
    run("index", "--langchain")
    first = run("find", "bridges repaired", "--method", "langchain")[1].splitlines()[0]
    assert "Sample budget report, page 4" in first and "[langchain ensemble #1]" in first


def test_langchain_search_without_its_index(data_dir: Path) -> None:
    run("index")
    code, output = run("eval", "--retriever", "langchain")
    assert code == 1
    assert output.strip() == "Error: no LangChain index yet: run policy-qa index --langchain"
