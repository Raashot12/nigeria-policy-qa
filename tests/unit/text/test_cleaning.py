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
        pytest.param("Intro\nPage 2 of 6\nBody", "Intro\nBody", id="rule3-page-n-of-m"),
        pytest.param("End.\n\f2\nNext.", "End.\n\nNext.", id="rule1-form-feed-is-a-page-break"),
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


def test_removes_lines_repeated_three_or_more_times() -> None:
    """Running headers and footers repeat on every page; real sentences almost never do."""
    footer = "Source: Example News | not the official PDF."
    text = f"{footer}\nOne.\n{footer}\nTwo.\n{footer}\nThree."
    assert clean_text(text) == "One.\nTwo.\nThree."


def test_keeps_lines_that_appear_only_twice() -> None:
    assert clean_text("Thank you.\nWe begin.\nThank you.") == "Thank you.\nWe begin.\nThank you."


def test_rejoins_a_sentence_broken_by_a_page_break() -> None:
    text = "persist over 2026, barring\n\nPage 1 of 6\n\n\fmajor supply shocks."
    assert clean_text(text) == "persist over 2026, barring major supply shocks."


def test_keeps_real_paragraph_breaks() -> None:
    assert clean_text("First paragraph.\n\nSecond paragraph.") == (
        "First paragraph.\n\nSecond paragraph."
    )


def test_cleans_a_pdf_extract(pdf_extract_path: Path) -> None:
    cleaned = clean_text(pdf_extract_path.read_text(encoding="utf-8"))
    assert "Source:" not in cleaned
    assert "Page 1 of 3" not in cleaned
    assert "\f" not in cleaned
    assert "persist, barring major supply shocks." in cleaned


def test_running_header_on_each_new_page_keeps_the_page_break() -> None:
    """The header starts each page (after the form feed); removing it must not lose the break."""
    text = "Header\nwe expect growth, barring\n\fHeader\nmajor shocks.\n\fHeader\nEnd."
    assert clean_text(text) == "we expect growth, barring major shocks.\n\nEnd."
