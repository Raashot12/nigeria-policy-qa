"""The real, committed budget data must load cleanly and be fully documented."""

from pathlib import Path

import pandas as pd
import pytest

from policy_qa.ingest.tabular import load_budget, load_year_facts

ROOT = Path(__file__).parents[2]
CURATED = ROOT / "data" / "curated"

# The 15 sector ministries chosen by the owner (design §6.2, 2026-12-26).
SECTOR_MINISTRIES = {
    "Agriculture",
    "Defence",
    "Education",
    "Environment",
    "Health",
    "Housing",
    "Humanitarian Affairs",
    "Interior",
    "Justice",
    "Police",
    "Power",
    "Transport",
    "Water Resources",
    "Works",
    "Youth",
}


@pytest.fixture(scope="module")
def budget() -> pd.DataFrame:
    return load_budget(CURATED / "fg_budget_by_ministry_2024_2026.csv")


@pytest.fixture(scope="module")
def facts() -> pd.DataFrame:
    return load_year_facts(CURATED / "year_facts.csv")


def test_budget_covers_three_years(budget: pd.DataFrame) -> None:
    assert set(budget["year"]) == {2024, 2025, 2026}


@pytest.mark.parametrize("year", [2024, 2025, 2026])
def test_every_year_has_the_15_sector_ministries(budget: pd.DataFrame, year: int) -> None:
    assert set(budget.loc[budget["year"] == year, "ministry"]) == SECTOR_MINISTRIES


def test_year_facts_cover_the_same_years(facts: pd.DataFrame) -> None:
    assert list(facts["year"]) == [2024, 2025, 2026]


def test_ministries_are_part_of_the_whole_budget(budget: pd.DataFrame, facts: pd.DataFrame) -> None:
    """The 15 ministries together must be less than the whole approved budget each year."""
    sums = budget.groupby("year")["total"].sum()
    for year, total_budget in zip(facts["year"], facts["total_budget"], strict=True):
        assert 0 < sums[year] < total_budget


def test_every_source_is_documented(budget: pd.DataFrame, facts: pd.DataFrame) -> None:
    readme = (ROOT / "data" / "README.md").read_text(encoding="utf-8")
    for source in set(budget["source"]) | set(facts["source"]):
        assert f"`{source}`" in readme, f"source {source!r} is not described in data/README.md"
