"""Answering from an index that is already in memory, as the web app does (no model calls)."""

import shutil
from pathlib import Path

import pytest

from policy_qa import pipeline
from policy_qa.app.limits import CountedLLM, DailyLimit, VisitLimit
from policy_qa.config import Settings
from policy_qa.core.exceptions import QueryError
from tests.fakes import FakeEmbedder, FakeLLM


@pytest.fixture
def settings(tmp_path: Path, fixture_corpus_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Settings for a built index of the two-document fixture library, with the threshold off."""
    (tmp_path / "corpus").mkdir()
    shutil.copy(fixture_corpus_dir / "sources.csv", tmp_path / "corpus" / "sources.csv")
    shutil.copytree(fixture_corpus_dir, tmp_path / "raw" / "corpus")
    monkeypatch.setattr(pipeline, "make_embedder", lambda settings: FakeEmbedder())
    settings = Settings(data_dir=tmp_path, answer_min_similarity=0, _env_file=None)
    pipeline.build_index(settings)
    return settings


def test_ask_loaded_reuses_the_index(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    loads = []
    real_load = pipeline.load_index

    def counting_load(settings: Settings) -> pipeline.LoadedIndex:
        loads.append(settings)
        return real_load(settings)

    monkeypatch.setattr(pipeline, "load_index", counting_load)
    engine = pipeline.load_engine(settings)
    llm = FakeLLM("Hospitals will receive new equipment [1].")
    first = pipeline.ask_loaded("hospitals new equipment", engine, llm)
    second = pipeline.ask_loaded("roads and bridges", engine, llm)
    assert len(loads) == 1
    assert len(llm.prompts) == 2
    assert first.status == "answered"
    assert first.citations[0].quote == first.hits[0].chunk.text
    assert second.question == "roads and bridges"


def test_ask_loaded_gives_the_same_answer_as_ask(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pipeline, "make_llm", lambda settings: FakeLLM("New equipment [1]."))
    engine = pipeline.load_engine(settings)
    question = "hospitals new equipment"
    assert pipeline.ask_loaded(question, engine, FakeLLM("New equipment [1].")) == pipeline.ask(
        question, settings
    )


def test_ask_loaded_below_threshold_makes_no_call(settings: Settings) -> None:
    strict = settings.model_copy(update={"answer_min_similarity": 0.99})
    llm = FakeLLM("should not be called [1].")
    answer = pipeline.ask_loaded("hospitals", pipeline.load_engine(strict), llm)
    assert answer.status == "not_found"
    assert llm.prompts == []


@pytest.mark.parametrize("question", ["???", "   "])
def test_ask_loaded_no_words(settings: Settings, question: str) -> None:
    llm = FakeLLM("should not be called [1].")
    with pytest.raises(QueryError, match="no words"):
        pipeline.ask_loaded(question, pipeline.load_engine(settings), llm)
    assert llm.prompts == []


def test_counted_only_when_claude_is_called(settings: Settings) -> None:
    """A question that needs no call ("not found" by the threshold) costs the visitor nothing."""
    day, visit = DailyLimit(15), VisitLimit(3)
    counted = CountedLLM(FakeLLM("New equipment [1]."), day, visit)
    strict = settings.model_copy(update={"answer_min_similarity": 0.99})
    pipeline.ask_loaded("hospitals", pipeline.load_engine(strict), counted)
    assert (day.left(), visit.left()) == (15, 3)
    pipeline.ask_loaded("hospitals", pipeline.load_engine(settings), counted)
    assert (day.left(), visit.left()) == (14, 2)
