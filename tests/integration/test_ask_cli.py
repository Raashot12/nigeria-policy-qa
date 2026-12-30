"""End-to-end tests of `policy-qa ask` on the fixture library, with FakeEmbedder and FakeLLM.

Nothing here calls the real model: `pipeline.make_llm` is replaced by a FakeLLM whose prompts
are recorded, so the tests can also prove when NO model call was made (no cost).
"""

import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from policy_qa import pipeline
from policy_qa.cli import app
from policy_qa.config import get_settings
from policy_qa.core.exceptions import LLMError
from tests.fakes import FakeEmbedder, FakeLLM

runner = CliRunner()


@pytest.fixture
def data_dir(
    tmp_path: Path, fixture_corpus_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Path]:
    (tmp_path / "corpus").mkdir()
    raw = tmp_path / "raw" / "corpus"
    raw.mkdir(parents=True)
    shutil.copy(fixture_corpus_dir / "sources.csv", tmp_path / "corpus" / "sources.csv")
    for name in ("sample_report.pdf", "sample_speech.html"):
        shutil.copy(fixture_corpus_dir / name, raw / name)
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


def index_and_ask(question: str) -> tuple[int, str]:
    assert runner.invoke(app, ["index"]).exit_code == 0
    result = runner.invoke(app, ["ask", question])
    return result.exit_code, result.output


def test_ask_answered_prints_answer_and_only_cited_sources(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def reply(prompt: str) -> str:
        n = next(line for line in prompt.splitlines() if "Sample budget report, page 3" in line)
        return f"Hospitals will receive new equipment {n.split(']')[0]}]."

    use_llm(monkeypatch, FakeLLM(reply))
    code, output = index_and_ask("hospitals new equipment")
    assert code == 0, output
    lines = output.splitlines()
    assert lines[0].startswith("Hospitals will receive new equipment [")
    assert "Sources:" in lines
    sources = lines[lines.index("Sources:") + 1 :]
    assert sources[0].endswith("Sample budget report, page 3")
    excerpt = " ".join(line.strip() for line in sources[1:] if line.startswith("    "))
    assert sources[1].startswith("    ") and "Hospitals will receive new equipment" in excerpt
    assert len([line for line in sources if line.startswith("[")]) == 1  # only what was cited


def test_ask_below_threshold_is_not_found_without_a_model_call(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = use_llm(monkeypatch, FakeLLM("should not be called [1]."))
    monkeypatch.setenv("POLICY_QA_ANSWER_MIN_SIMILARITY", "0.99")
    get_settings.cache_clear()
    code, output = index_and_ask("hospitals")
    assert (code, output.strip()) == (0, "Not found in the provided documents.")
    assert llm.prompts == []


def test_ask_model_not_found_reply(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use_llm(monkeypatch, FakeLLM("Not found in the provided documents."))
    code, output = index_and_ask("the 2027 police budget")
    assert (code, output.strip()) == (0, "Not found in the provided documents.")


def test_ask_unverified_shows_closest_passages(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_llm(monkeypatch, FakeLLM("Hospitals get equipment, trust me."))
    code, output = index_and_ask("hospitals new equipment")
    assert code == 0
    lines = output.splitlines()
    assert lines[0] == (
        "Could not produce an answer whose citations and figures check out. "
        "The closest passages are:"
    )
    assert "trust me" not in output
    assert lines[1].startswith("1. (")


@pytest.mark.parametrize("question", ["???", "   "])
def test_ask_empty_question_errors_before_any_model_call(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, question: str
) -> None:
    """Review Focus 4: no words, no search, no model call, no cost."""
    llm = use_llm(monkeypatch, FakeLLM("x [1]."))
    code, output = index_and_ask(question)
    assert code == 1 and output.startswith("Error:")
    assert llm.prompts == []


def test_ask_llm_error_is_one_line(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Review Focus 3."""
    message = "not signed in to the Claude API: run `ant auth login` or set ANTHROPIC_API_KEY"
    use_llm(monkeypatch, FakeLLM(error=LLMError(message)))
    code, output = index_and_ask("hospitals")
    assert code == 1 and output.strip() == f"Error: {message}"


def test_ask_before_index(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use_llm(monkeypatch, FakeLLM("x [1]."))
    result = runner.invoke(app, ["ask", "hospitals"])
    assert result.exit_code == 1
    assert result.output.strip() == "Error: no index yet: run policy-qa index"


def test_ask_output_is_ascii(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Review Focus 5."""
    use_llm(
        monkeypatch,
        FakeLLM("It sets aside \u20a63.5 trillion for \u201ccritical\u201d roads \u2013 rail [1]."),
    )
    code, output = index_and_ask("infrastructure roads rail")
    assert code == 0 and output.isascii()
    assert 'N3.5 trillion for "critical" roads - rail [1].' in output


def test_ask_sends_answer_passages_sources(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """8 sources by default, or every passage when the library has fewer."""
    llm = use_llm(monkeypatch, FakeLLM("x [1]."))
    index_and_ask("budget")
    passages = len(pipeline.load_index(get_settings()).chunks)
    sent = [line for line in llm.prompts[0].splitlines() if line[:1] == "[" and "] Sample" in line]
    assert len(sent) == min(8, passages)


def test_ask_strips_markdown_and_wraps_and_sorts_sources(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Seen on the first real answer: **bold**, unwrapped excerpts, sources out of order."""
    use_llm(monkeypatch, FakeLLM("The **main** point [2]. Another *point* [1]."))
    code, output = index_and_ask("budget")
    assert code == 0, output
    assert "**" not in output and "*point*" not in output
    assert "The main point [2]. Another point [1]." in output
    lines = output.splitlines()
    assert all(len(line) <= 96 for line in lines)
    numbered = [line[:3] for line in lines[lines.index("Sources:") + 1 :] if line.startswith("[")]
    assert numbered == ["[1]", "[2]"]


def test_ask_uses_search_method(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With BM25, only passages containing the words are sent: here just page 4."""
    llm = use_llm(monkeypatch, FakeLLM("x [1]."))
    monkeypatch.setenv("POLICY_QA_SEARCH_METHOD", "bm25")
    get_settings.cache_clear()
    index_and_ask("bridges repaired")
    sources = [
        line for line in llm.prompts[0].splitlines() if line[:1] == "[" and "] Sample" in line
    ]
    assert sources == ["[1] Sample budget report, page 4"]


def test_ask_hybrid_below_semantic_threshold_is_not_found_without_a_call(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review Focus 4: BM25 finds the words, but the semantic threshold still decides."""
    llm = use_llm(monkeypatch, FakeLLM("x [1]."))
    monkeypatch.setenv("POLICY_QA_SEARCH_METHOD", "hybrid")
    monkeypatch.setenv("POLICY_QA_ANSWER_MIN_SIMILARITY", "0.99")
    get_settings.cache_clear()
    code, output = index_and_ask("bridges repaired")
    assert (code, output.strip()) == (0, "Not found in the provided documents.")
    assert llm.prompts == []


# --- the LangChain backend when the optional extra isn't installed (Stage 3b, Review Focus 1) ----


@pytest.fixture
def no_langchain(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every import of the LangChain corner fail as it does without the extra."""

    def missing(name: str) -> None:
        raise ModuleNotFoundError("No module named 'langchain_core'", name="langchain_core")

    monkeypatch.setattr(pipeline.importlib, "import_module", missing)


@pytest.mark.parametrize("command", [["ask", "schools"], ["find", "schools"]])
def test_langchain_backend_without_the_extra_errors_cleanly(
    data_dir: Path, no_langchain: None, monkeypatch: pytest.MonkeyPatch, command: list[str]
) -> None:
    monkeypatch.setenv("POLICY_QA_BACKEND", "langchain")
    get_settings.cache_clear()
    result = runner.invoke(app, command)
    assert result.exit_code == 1
    assert result.output.strip() == (
        "Error: LangChain isn't installed: run uv sync --extra langchain"
    )


def test_handmade_still_works_without_the_extra(
    data_dir: Path, no_langchain: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_llm(monkeypatch, FakeLLM("Hospitals will receive new equipment [1]."))
    code, output = index_and_ask("hospitals new equipment")
    assert code == 0, output
