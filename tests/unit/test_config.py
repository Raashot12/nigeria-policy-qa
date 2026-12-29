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
