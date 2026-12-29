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


# --- Stage 3: documents, a tiny library and a golden set (rebuilt by fixtures/make_fixtures.py) ---


@pytest.fixture
def sample_pdf_path() -> Path:
    """A 4-page text PDF. Pages 1, 3 and 4 carry the header "Federal Budget Office" and a
    "Page N" footer; page 2 is completely blank. Page 1 is about schools, page 3 about
    hospitals, page 4 about roads and bridges."""
    return FIXTURES_DIR / "sample_report.pdf"


@pytest.fixture
def encrypted_pdf_path() -> Path:
    """A one-page PDF locked with the password "secret"."""
    return FIXTURES_DIR / "encrypted.pdf"


@pytest.fixture
def image_only_pdf_path() -> Path:
    """Two pages with no text at all, as a scanned document looks to a text extractor."""
    return FIXTURES_DIR / "image_only.pdf"


@pytest.fixture
def sample_html_path() -> Path:
    """A saved web page: a heading and two paragraphs (one with a naira sign, curly quotes and
    an en dash), plus a menu, a script and a footer that must be ignored."""
    return FIXTURES_DIR / "sample_speech.html"


@pytest.fixture
def fixture_corpus_dir() -> Path:
    """A two-document library (sample_report.pdf, sample_speech.html) with its sources.csv."""
    return FIXTURES_DIR / "corpus"


@pytest.fixture
def golden_sample_path() -> Path:
    """Four golden questions over the fixture library: q1, q2, q4 are dev, q3 is test."""
    return FIXTURES_DIR / "golden_sample.jsonl"
