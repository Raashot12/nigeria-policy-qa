"""End-to-end tests of the LangChain version through the CLI, on the fixture library, with fakes.

Skipped when the optional extra isn't installed.
"""

import json
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

pytest.importorskip("langchain_core")

from policy_qa import pipeline
from policy_qa.cli import app
from policy_qa.config import get_settings
from policy_qa.integrations.langchain import chain
from policy_qa.integrations.langchain import index as lc_index
from tests.fakes import FakeEmbedder, FakeLangChainEmbeddings
from tests.langchain_fakes import FakeChat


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


# --- POLICY_QA_BACKEND=langchain ---------------------------------------------------------------


@pytest.fixture
def chat(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> FakeChat:
    """The LangChain backend switched on, with a fake chat model and only its own index built."""
    fake = FakeChat(reply="Bridges will be repaired [1].")
    monkeypatch.setattr(chain, "make_chat_model", lambda settings: fake)
    monkeypatch.setenv("POLICY_QA_BACKEND", "langchain")
    get_settings.cache_clear()
    run("index", "--langchain")
    return fake


def test_ask_langchain_backend_end_to_end_with_fakes(chat: FakeChat) -> None:
    code, output = run("ask", "bridges repaired rainy season")
    assert code == 0, output
    assert output.splitlines()[0] == "Bridges will be repaired [1]."
    assert "[1] Sample budget report, page 4" in output
    assert len(chat.prompts) == 1


def test_ask_langchain_question_without_words_errors_before_any_call(chat: FakeChat) -> None:
    """Review Focus 5."""
    code, output = run("ask", "???")
    assert code == 1
    assert "The question has no words to search for" in output
    assert chat.prompts == []


def test_find_uses_langchain_when_it_is_the_backend(chat: FakeChat) -> None:
    code, output = run("find", "bridges repaired")
    assert code == 0, output
    assert "[langchain ensemble #1]" in output.splitlines()[0]


@pytest.fixture
def questions(data_dir: Path) -> None:
    golden = {
        "id": "q1",
        "question": "bridges repaired rainy season",
        "doc_id": "sample_report",
        "pages": [4],
        "evidence": "Bridges will be repaired",
        "split": "dev",
        "answer": "repaired",
    }
    missing = {"id": "n1", "question": "Lagos State budget", "split": "dev"}
    (data_dir / "eval" / "golden_qa.jsonl").write_text(json.dumps(golden) + "\n", encoding="utf-8")
    (data_dir / "eval" / "not_found.jsonl").write_text(json.dumps(missing) + "\n", encoding="utf-8")


def test_eval_answers_langchain_records_backend(
    data_dir: Path, chat: FakeChat, questions: None
) -> None:
    code, output = run("eval", "--answers", "--yes")
    assert code == 0, output
    assert "Backend: langchain" in output
    assert "This will make 2 calls" in output
    assert len(chat.prompts) == 2
    (saved,) = (data_dir / "eval" / "runs").glob("*-dev.jsonl")
    record = json.loads(saved.read_text(encoding="utf-8").splitlines()[0])
    assert record["result"] == "correct"
    assert record["settings"]["backend"] == "langchain"
    assert record["settings"]["search_method"] == "langchain"


def test_threshold_report_uses_langchain_scores(chat: FakeChat, questions: None) -> None:
    code, output = run("eval", "--answers", "--threshold-report")
    assert code == 0, output  # our own index was never built, so this can only be LangChain's
    assert "q1" in output and "Suggested threshold:" in output
    assert chat.prompts == []
