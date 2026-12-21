"""End-to-end tests of the `policy-qa` command line."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from policy_qa.cli import app
from policy_qa.config import get_settings

runner = CliRunner()


def test_help_works() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "Policy & Budget Q&A Assistant" in result.output


# --- search ---------------------------------------------------------------------------------


def test_search_finds_inflation(sample_speech_path: Path) -> None:
    result = runner.invoke(app, ["search", str(sample_speech_path), "inflation"])
    assert result.exit_code == 0
    assert "Inflation remains our biggest challenge." in result.output
    assert "matched: inflation" in result.output


def test_search_shows_rank_id_and_score(sample_speech_path: Path) -> None:
    result = runner.invoke(app, ["search", str(sample_speech_path), "inflation", "subsidy"])
    assert result.exit_code == 0
    assert "#1 [budget_speech_sample:s4] score=0.50 (matched: inflation)" in result.output
    assert result.output.count("score=0.50") == 3


def test_search_k_limits_the_hits(sample_speech_path: Path) -> None:
    result = runner.invoke(app, ["search", str(sample_speech_path), "inflation", "--k", "1"])
    assert result.exit_code == 0
    assert "#1 " in result.output
    assert "#2 " not in result.output


def test_search_no_match(sample_speech_path: Path) -> None:
    result = runner.invoke(app, ["search", str(sample_speech_path), "spaceship"])
    assert result.exit_code == 0
    assert "No matches for: spaceship" in result.output


def test_search_query_with_no_words(sample_speech_path: Path) -> None:
    result = runner.invoke(app, ["search", str(sample_speech_path), ",,"])
    assert result.exit_code == 1
    assert "Error:" in result.output
    assert "Traceback" not in result.output


def test_search_help_mentions_exact_matching() -> None:
    result = runner.invoke(app, ["search", "--help"])
    assert result.exit_code == 0
    assert "whole-word" in result.output


# --- errors ---------------------------------------------------------------------------------


def test_missing_file(tmp_path: Path) -> None:
    result = runner.invoke(app, ["search", str(tmp_path / "x.txt"), "budget"])
    assert result.exit_code == 1
    assert "not found" in result.output
    assert "Traceback" not in result.output


def test_empty_file(tmp_path: Path) -> None:
    p = tmp_path / "e.txt"
    p.write_text(" ", encoding="utf-8")
    result = runner.invoke(app, ["stats", str(p)])
    assert result.exit_code == 1
    assert "empty" in result.output


@pytest.mark.parametrize("command", ["stats", "search"])
def test_undecodable_file_is_a_clean_error(tmp_path: Path, command: str) -> None:
    p = tmp_path / "binary.txt"
    p.write_bytes(b"Budget \x81 text")
    args = [command, str(p)] + (["budget"] if command == "search" else [])
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert "Error:" in result.output
    assert "Traceback" not in result.output


@pytest.fixture
def fresh_settings() -> Iterator[None]:
    """Settings are cached; clear the cache so a test's environment variables are read."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_bad_log_level_is_a_clean_error(
    sample_speech_path: Path, monkeypatch: pytest.MonkeyPatch, fresh_settings: None
) -> None:
    monkeypatch.setenv("POLICY_QA_LOG_LEVEL", "verbose")
    result = runner.invoke(app, ["stats", str(sample_speech_path)])
    assert result.exit_code == 1
    assert "Error:" in result.output
    assert "POLICY_QA_LOG_LEVEL" in result.output
    assert "Traceback" not in result.output


# --- stats ----------------------------------------------------------------------------------


def test_stats(sample_speech_path: Path) -> None:
    result = runner.invoke(app, ["stats", str(sample_speech_path), "--top", "5"])
    assert result.exit_code == 0
    assert "Total words: 56" in result.output
    assert "Unique words:" in result.output
    assert "education" in result.output
