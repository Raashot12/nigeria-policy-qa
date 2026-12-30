"""Tests for settings and logging setup."""

import logging

import pytest
from pydantic import ValidationError

from policy_qa.config import Settings
from policy_qa.logging_setup import configure_logging


def test_settings_read_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POLICY_QA_LOG_LEVEL", "DEBUG")
    assert Settings().log_level == "DEBUG"


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("POLICY_QA_LOG_LEVEL", raising=False)
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.log_level == "INFO"
    assert s.data_dir.name == "data"


def test_configure_logging_sets_root_level() -> None:
    configure_logging("WARNING")
    assert logging.getLogger().level == logging.WARNING


def test_log_level_is_case_insensitive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POLICY_QA_LOG_LEVEL", "debug")
    assert Settings().log_level == "DEBUG"


def test_unknown_log_level_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POLICY_QA_LOG_LEVEL", "verbose")
    with pytest.raises(ValidationError):
        Settings()


def test_settings_derive_paths_from_data_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    from pathlib import Path

    monkeypatch.setenv("POLICY_QA_DATA_DIR", "/x")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.index_dir == Path("/x/index")
    assert s.corpus_dir == Path("/x/corpus")
    assert s.raw_corpus_dir == Path("/x/raw/corpus")
    assert s.golden_path == Path("/x/eval/golden_qa.jsonl")
    assert s.not_found_path == Path("/x/eval/not_found.jsonl")


def test_search_settings_defaults() -> None:
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert (s.chunk_max_words, s.chunk_overlap_sentences) == (80, 1)
    assert s.passage_headers is False


@pytest.mark.parametrize(
    ("name", "value"), [("CHUNK_MAX_WORDS", "19"), ("CHUNK_OVERLAP_SENTENCES", "-1")]
)
def test_search_settings_limits(monkeypatch: pytest.MonkeyPatch, name: str, value: str) -> None:
    monkeypatch.setenv(f"POLICY_QA_{name}", value)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_configure_logging_quiets_noisy_libraries() -> None:
    """Model downloads log every web request at INFO; only our own INFO messages should show."""
    configure_logging("INFO")
    for name in ("httpx", "huggingface_hub", "sentence_transformers", "transformers"):
        assert logging.getLogger(name).getEffectiveLevel() >= logging.WARNING, name
    assert logging.getLogger("policy_qa.pipeline").getEffectiveLevel() == logging.INFO


def test_llm_settings_defaults() -> None:
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert (s.llm_model, s.llm_effort) == ("claude-opus-5-5", "medium")
    assert (s.answer_passages, s.answer_min_similarity) == (20, 0.47)


@pytest.mark.parametrize(
    ("name", "value"),
    [("ANSWER_PASSAGES", "0"), ("ANSWER_MIN_SIMILARITY", "1.5"), ("LLM_EFFORT", "extreme")],
)
def test_answer_settings_limits(monkeypatch: pytest.MonkeyPatch, name: str, value: str) -> None:
    monkeypatch.setenv(f"POLICY_QA_{name}", value)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_llm_settings_do_not_touch_the_manifest(monkeypatch: pytest.MonkeyPatch) -> None:
    """Changing the answering model must not make the search index out of date."""
    from policy_qa import pipeline

    before = pipeline._manifest(Settings(_env_file=None), [])  # type: ignore[call-arg]
    for name, value in [
        ("LLM_MODEL", "claude-haiku-5-5"),
        ("LLM_EFFORT", "low"),
        ("ANSWER_PASSAGES", "5"),
        ("ANSWER_MIN_SIMILARITY", "0.3"),
    ]:
        monkeypatch.setenv(f"POLICY_QA_{name}", value)
    assert pipeline._manifest(Settings(_env_file=None), []) == before  # type: ignore[call-arg]


def test_search_method_default_and_choices(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Settings(_env_file=None).search_method == "hybrid"  # type: ignore[call-arg]
    monkeypatch.setenv("POLICY_QA_SEARCH_METHOD", "fuzzy")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_search_method_does_not_touch_the_manifest(monkeypatch: pytest.MonkeyPatch) -> None:
    from policy_qa import pipeline

    before = pipeline._manifest(Settings(_env_file=None), [])  # type: ignore[call-arg]
    monkeypatch.setenv("POLICY_QA_SEARCH_METHOD", "bm25")  # not the default, so it really changes
    assert pipeline._manifest(Settings(_env_file=None), []) == before  # type: ignore[call-arg]


def test_backend_default_and_choices(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Settings(_env_file=None).backend == "handmade"  # type: ignore[call-arg]
    monkeypatch.setenv("POLICY_QA_BACKEND", "langchain")
    assert Settings(_env_file=None).backend == "langchain"  # type: ignore[call-arg]
    monkeypatch.setenv("POLICY_QA_BACKEND", "fuzzy")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_backend_does_not_touch_the_manifest(monkeypatch: pytest.MonkeyPatch) -> None:
    from policy_qa import pipeline

    before = pipeline._manifest(Settings(_env_file=None), [])  # type: ignore[call-arg]
    monkeypatch.setenv("POLICY_QA_BACKEND", "langchain")
    changed = Settings(_env_file=None)  # type: ignore[call-arg]
    assert changed.backend == "langchain"
    assert pipeline._manifest(changed, []) == before
