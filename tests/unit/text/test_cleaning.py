"""Spec tests for clean_text. Together, these tests define what "correct" means for Task 4."""

from pathlib import Path

import pytest

from policy_qa.text.cleaning import clean_text


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        pytest.param("a\r\nb", "a\nb", id="rule1-windows-line-endings"),
        pytest.param("a\rb", "a\nb", id="rule1-old-mac-line-endings"),
        pytest.param(
            "healthcare infra-\nstructure", "healthcare infrastructure", id="rule2-join-hyphen"
        ),
        pytest.param("2025-\nBudget", "2025-\nBudget", id="rule2-uppercase-next-line-not-joined"),
        pytest.param(
            "End of page.\n\n   2   \n\nNext page.",
            "End of page.\n\nNext page.",
            id="rule3-bare-page-number",
        ),
        pytest.param("Intro\nPage 3\nBody", "Intro\nBody", id="rule3-page-word"),
        pytest.param("Intro\nPAGE 12\nBody", "Intro\nBody", id="rule3-ignores-case"),
        pytest.param("too    many\tspaces", "too many spaces", id="rule4-collapse-spaces"),
        pytest.param("  a  \n  b ", "a\nb", id="rule5-strip-lines"),
        pytest.param("a\n\n\n\nb", "a\n\nb", id="rule6-collapse-newlines"),
        pytest.param("\n\n  hello  \n\n", "hello", id="rule7-strip-text"),
        pytest.param(
            "Hon. Speaker, N3.5 trillion!",
            "Hon. Speaker, N3.5 trillion!",
            id="keeps-case-and-punctuation",
        ),
    ],
)
def test_clean_text_rules(raw: str, expected: str) -> None:
    assert clean_text(raw) == expected


def test_keeps_numbers_inside_sentences() -> None:
    """Only a line that is JUST a page number is removed, not a number in a sentence."""
    assert clean_text("We spent 2 trillion.") == "We spent 2 trillion."


def test_clean_text_is_idempotent(sample_speech_path: Path) -> None:
    """Cleaning already-clean text must change nothing."""
    raw = sample_speech_path.read_text(encoding="utf-8")
    once = clean_text(raw)
    assert clean_text(once) == once


def test_cleans_the_sample_speech(sample_speech_path: Path) -> None:
    cleaned = clean_text(sample_speech_path.read_text(encoding="utf-8"))
    assert "infrastructure" in cleaned
    assert "\n2\n" not in cleaned
    assert "challenge. We will" in cleaned
    assert cleaned.startswith("BUDGET SPEECH 2026")
