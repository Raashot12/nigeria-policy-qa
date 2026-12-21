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


@pytest.fixture
def pdf_extract_path() -> Path:
    """Text as ``pdftotext`` gives it: a footer and "Page N of M" on every page, a form feed
    where each new page starts, a sentence broken across a page, numbered paragraphs,
    ``1)`` list items and an ``A.``-style section heading. Modelled on a real budget speech.
    """
    return FIXTURES_DIR / "pdf_extract_sample.txt"
