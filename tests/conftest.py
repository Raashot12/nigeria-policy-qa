"""Fixtures shared by every test file (pytest finds this file automatically)."""

from pathlib import Path

import matplotlib
import pytest

# Draw charts in memory only: tests must never open a window (and CI has no screen).
matplotlib.use("Agg")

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


@pytest.fixture
def budget_csv_path() -> Path:
    """Three ministries over 2024-2026 in round numbers, so every answer can be worked out by hand.

    Livestock has no 2024 row (it was created in 2025), and Health is renamed in 2025.
    See "Shared test data" in docs/plans/2026-12-25-stage-2-budget-explorer.md for the answers.
    """
    return FIXTURES_DIR / "budget_sample.csv"


@pytest.fixture
def year_facts_csv_path() -> Path:
    """Price index (100, 125, 150) and whole-budget totals for 2024-2026 (see budget_sample.csv)."""
    return FIXTURES_DIR / "year_facts_sample.csv"
