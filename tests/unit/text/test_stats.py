"""Spec tests for word statistics. Together, these tests define what "correct" means for Task 6."""

from pathlib import Path

import pytest

from policy_qa.text.cleaning import clean_text
from policy_qa.text.stats import STOPWORDS, count_words, tokenize, word_frequencies

PHRASE = "the budget and the budget plan"


def test_tokenize_lowercases_and_drops_punctuation() -> None:
    assert tokenize("Education, EDUCATION and education's future!") == [
        "education",
        "education",
        "and",
        "education's",
        "future",
    ]


def test_tokenize_keeps_numbers_and_hyphenated_words() -> None:
    assert tokenize("N3.5 trillion for state-owned firms in 2026.") == [
        "n3.5",
        "trillion",
        "for",
        "state-owned",
        "firms",
        "in",
        "2026",
    ]


def test_curly_apostrophes_match_straight_ones() -> None:
    """Word turns ' into ’ automatically. Both must give the same token."""
    assert tokenize("Nigeria\u2019s budget") == ["nigeria's", "budget"]
    assert tokenize("Nigeria\u2019s budget") == tokenize("Nigeria's budget")
    assert tokenize("\u2018quoted\u2019") == ["quoted"]


def test_tokenize_drops_dangling_punctuation() -> None:
    """A hyphen or apostrophe only joins two words; on its own it is dropped."""
    assert tokenize("- dash - and 'quotes'") == ["dash", "and", "quotes"]


def test_count_words() -> None:
    assert count_words("The budget, the plan.") == 4


def test_frequencies_without_stopwords() -> None:
    assert word_frequencies(PHRASE) == [("budget", 2), ("plan", 1)]


def test_frequencies_with_stopwords_sorted_by_count_then_word() -> None:
    assert word_frequencies(PHRASE, remove_stopwords=False) == [
        ("budget", 2),
        ("the", 2),
        ("and", 1),
        ("plan", 1),
    ]


def test_top_n() -> None:
    assert word_frequencies(PHRASE, top_n=1) == [("budget", 2)]
    assert word_frequencies(PHRASE, remove_stopwords=False, top_n=2) == [
        ("budget", 2),
        ("the", 2),
    ]


def test_options_are_keyword_only() -> None:
    """``word_frequencies(text, False)`` is unclear to a reader, so it must be refused."""
    with pytest.raises(TypeError):
        word_frequencies(PHRASE, False)  # type: ignore[misc]


def test_stopwords_minimum() -> None:
    assert {"the", "and", "of", "a", "to", "in"} <= STOPWORDS


def test_stopwords_are_lowercase() -> None:
    """Tokens are lowercase, so an uppercase stopword could never match anything."""
    assert all(word == word.lower() for word in STOPWORDS)


def test_empty() -> None:
    assert tokenize("") == []
    assert count_words("") == 0
    assert word_frequencies("") == []


def test_sample_speech_statistics(sample_speech_path: Path) -> None:
    text = clean_text(sample_speech_path.read_text(encoding="utf-8"))
    assert count_words(text) == 56
    frequencies = dict(word_frequencies(text))
    assert frequencies["education"] == 2
    assert frequencies["inflation"] == 2
    assert "the" not in frequencies
