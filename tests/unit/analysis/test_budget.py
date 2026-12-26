"""Spec tests for budget analysis (part 1). Together, they define "correct" for Stage 2, Task 4.

The fixtures load tests/fixtures/budget_sample.csv and year_facts_sample.csv; the known answers
are listed under "Shared test data" in docs/plans/2026-12-25-stage-2-budget-explorer.md.
"""

from pathlib import Path

import pandas as pd
import pytest

from policy_qa.analysis.budget import change_between, to_real_terms, top_n
from policy_qa.core.exceptions import DataValidationError, QueryError
from policy_qa.ingest.tabular import load_budget, load_year_facts

BILLION = 1_000_000_000


@pytest.fixture
def df(budget_csv_path: Path) -> pd.DataFrame:
    return load_budget(budget_csv_path)


@pytest.fixture
def facts(year_facts_csv_path: Path) -> pd.DataFrame:
    return load_year_facts(year_facts_csv_path)


# --- top_n --------------------------------------------------------------------------------------


def test_top_n(df: pd.DataFrame) -> None:
    result = top_n(df, 2026, 2)
    assert list(result["ministry"]) == ["Education", "Health"]
    assert list(result["total"]) == [400 * BILLION, 300 * BILLION]


def test_top_n_keeps_columns_and_resets_the_index(df: pd.DataFrame) -> None:
    result = top_n(df, 2026, 2)
    assert list(result.columns) == list(df.columns)
    assert list(result.index) == [0, 1]


def test_top_n_by_another_column(df: pd.DataFrame) -> None:
    assert list(top_n(df, 2026, 1, column="capital")["ministry"]) == ["Education"]


def test_top_n_asking_for_more_than_exist(df: pd.DataFrame) -> None:
    assert len(top_n(df, 2026)) == 3  # the default n=10, but only 3 ministries in 2026


def test_unknown_year_is_a_query_error(df: pd.DataFrame) -> None:  # Review Focus 4
    with pytest.raises(QueryError, match=r"2023.*2024, 2025, 2026"):
        top_n(df, 2023)


def test_n_below_one_is_a_query_error(df: pd.DataFrame) -> None:
    with pytest.raises(QueryError):
        top_n(df, 2026, 0)


def test_top_n_does_not_change_its_input(df: pd.DataFrame) -> None:
    before = df.copy()
    top_n(df, 2026, 2)
    pd.testing.assert_frame_equal(df, before)


# --- change_between -----------------------------------------------------------------------------


def test_change_between_nominal(df: pd.DataFrame) -> None:
    result = change_between(df, 2024, 2026)
    assert list(result.columns) == ["ministry", "from_value", "to_value", "change", "pct_change"]
    assert list(result["ministry"]) == ["Health", "Education"]  # +100% first; Livestock excluded
    by_ministry = result.set_index("ministry")
    assert by_ministry.loc["Education", "from_value"] == 300 * BILLION
    assert by_ministry.loc["Education", "to_value"] == 400 * BILLION
    assert by_ministry.loc["Education", "change"] == 100 * BILLION
    assert by_ministry.loc["Education", "pct_change"] == pytest.approx(33.333, abs=0.01)
    assert by_ministry.loc["Health", "pct_change"] == pytest.approx(100.0)


def test_a_ministry_with_no_change_shows_zero(df: pd.DataFrame) -> None:
    """2024 -> 2025: Education stays at 300 bn (0%), Health rises to 200 bn (+33.3%)."""
    result = change_between(df, 2024, 2025)
    assert list(result["ministry"]) == ["Health", "Education"]
    assert result.set_index("ministry").loc["Education", "pct_change"] == 0.0


def test_change_between_same_year_is_a_query_error(df: pd.DataFrame) -> None:
    with pytest.raises(QueryError):
        change_between(df, 2025, 2025)


def test_change_between_unknown_year_is_a_query_error(df: pd.DataFrame) -> None:
    with pytest.raises(QueryError, match="2030"):
        change_between(df, 2024, 2030)


# --- to_real_terms ------------------------------------------------------------------------------


def test_real_terms(df: pd.DataFrame, facts: pd.DataFrame) -> None:
    result = to_real_terms(df, facts)
    education_2026 = result[(result["year"] == 2026) & (result["ministry"] == "Education")]
    assert education_2026["total_real"].item() == pytest.approx(266_666_666_666.67, rel=1e-9)
    assert education_2026["capital_real"].item() == pytest.approx(100 * BILLION, rel=1e-9)
    assert "total_real" not in df.columns  # the input is not changed


def test_base_year_amounts_are_unchanged(df: pd.DataFrame, facts: pd.DataFrame) -> None:
    result = to_real_terms(df, facts)
    in_2024 = result[result["year"] == 2024]
    assert list(in_2024["total_real"]) == pytest.approx(list(in_2024["total"]))


def test_real_change_shows_a_cut(df: pd.DataFrame, facts: pd.DataFrame) -> None:
    """Education: +33% on paper from 2024 to 2026, but -11% once inflation is removed."""
    result = change_between(to_real_terms(df, facts), 2024, 2026, column="total_real")
    assert result.set_index("ministry").loc["Education", "pct_change"] == pytest.approx(
        -11.111, abs=0.01
    )


def test_missing_cpi_for_a_year(df: pd.DataFrame, facts: pd.DataFrame) -> None:
    with pytest.raises(DataValidationError, match="cpi"):
        to_real_terms(df, facts[facts["year"] != 2025])


def test_missing_cpi_for_the_base_year(df: pd.DataFrame, facts: pd.DataFrame) -> None:
    with pytest.raises(DataValidationError, match="cpi"):
        to_real_terms(df, facts, base_year=2023)
