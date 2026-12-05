"""Fixtures shared by every test file (pytest finds this file automatically)."""

from pathlib import Path

import pytest

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def sample_speech_path() -> Path:
    """A short, deliberately messy budget speech.

    It contains the problems real documents have: a page-number line, a word hyphenated across
    a line break, extra spaces, abbreviations ("Hon.") and decimals ("N3.5").
    """
    return FIXTURES_DIR / "budget_speech_sample.txt"
