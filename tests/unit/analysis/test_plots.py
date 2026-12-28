"""Spec tests for the budget charts. Together, they define "correct" for Stage 2, Task 6.

A test can't look at a picture, so these read the chart's parts instead: the bar lengths, the
tick labels, the axis labels and the title. Bars are measured in billions of naira.
"""

from pathlib import Path

import pandas as pd
import pytest
from matplotlib.figure import Figure
from matplotlib.text import Text

from policy_qa.analysis.budget import to_real_terms
from policy_qa.analysis.plots import ministry_trend, top_n_bar
from policy_qa.core.exceptions import DataValidationError, QueryError
from policy_qa.ingest.tabular import load_budget, load_year_facts


@pytest.fixture
def df(budget_csv_path: Path) -> pd.DataFrame:
    return load_budget(budget_csv_path)


@pytest.fixture
def real_df(df: pd.DataFrame, year_facts_csv_path: Path) -> pd.DataFrame:
    return to_real_terms(df, load_year_facts(year_facts_csv_path))


def tick_texts(labels: list[Text]) -> list[str]:
    return [label.get_text() for label in labels]


# --- top_n_bar ----------------------------------------------------------------------------------


def test_top_n_bar(df: pd.DataFrame) -> None:
    fig = top_n_bar(df, 2026, 2)
    assert isinstance(fig, Figure)
    ax = fig.axes[0]
    assert tick_texts(ax.get_yticklabels()) == ["Health", "Education"]  # largest at the TOP
    assert [bar.get_width() for bar in ax.patches] == [300, 400]  # in billions
    assert ax.get_xlim()[0] == 0
    assert ax.get_xlabel() == "billion naira"
    assert "2026" in ax.get_title()
    assert "15 sector ministries" in ax.get_title()  # design 6.2: Finance is left out


def test_top_n_bar_real(real_df: pd.DataFrame) -> None:
    ax = top_n_bar(real_df, 2026, 2, real=True).axes[0]
    assert ax.get_xlabel() == "billion naira, 2024 prices"
    assert [bar.get_width() for bar in ax.patches] == pytest.approx([200, 266.667], abs=0.001)


def test_top_n_bar_real_needs_real_columns(df: pd.DataFrame) -> None:
    with pytest.raises(DataValidationError, match="to_real_terms"):
        top_n_bar(df, 2026, real=True)


def test_top_n_bar_unknown_year(df: pd.DataFrame) -> None:
    with pytest.raises(QueryError, match="2023"):
        top_n_bar(df, 2023)


# --- ministry_trend -----------------------------------------------------------------------------


def test_ministry_trend(df: pd.DataFrame) -> None:
    fig = ministry_trend(df, "Education")
    assert isinstance(fig, Figure)
    ax = fig.axes[0]
    assert tick_texts(ax.get_xticklabels()) == ["2024", "2025", "2026"]
    assert [bar.get_height() for bar in ax.patches] == [300, 300, 400]
    assert ax.get_ylim()[0] == 0
    assert ax.get_ylabel() == "billion naira"
    assert "Education" in ax.get_title()


def test_ministry_trend_skips_missing_years(df: pd.DataFrame) -> None:
    ax = ministry_trend(df, "Livestock").axes[0]  # Livestock has no 2024 row
    assert tick_texts(ax.get_xticklabels()) == ["2025", "2026"]


def test_ministry_trend_real(real_df: pd.DataFrame) -> None:
    """Education in 2024 prices: 300, then 300 x 100/125 = 240, then 400 x 100/150 = 266.7."""
    ax = ministry_trend(real_df, "Education", real=True).axes[0]
    assert ax.get_ylabel() == "billion naira, 2024 prices"
    heights = [bar.get_height() for bar in ax.patches]
    assert heights == pytest.approx([300, 240, 266.667], abs=0.001)


def test_ministry_trend_unknown_ministry(df: pd.DataFrame) -> None:
    with pytest.raises(QueryError, match="Helth"):
        ministry_trend(df, "Helth")


def test_ministry_trend_real_needs_real_columns(df: pd.DataFrame) -> None:
    with pytest.raises(DataValidationError, match="to_real_terms"):
        ministry_trend(df, "Education", real=True)
