"""Answer questions about the budget: who gets the most, what changed, and what it's really worth.

Every function takes a DataFrame and returns a NEW DataFrame. None of them prints anything or
changes the DataFrame it was given.
"""

import pandas as pd

from policy_qa.core.exceptions import DataValidationError, QueryError

BILLION = 1_000_000_000


def top_n(df: pd.DataFrame, year: int, n: int = 10, *, column: str = "total") -> pd.DataFrame:
    """Return the ``n`` ministries with the largest ``column`` in ``year``, largest first.

    The result keeps all the original columns and has a fresh index (0, 1, 2, ...).
    Raises ``QueryError`` if ``year`` isn't in the data (the message names the year and lists the
    years that are), or if ``n`` is less than 1.
    """
    _check_year(df, year)
    if n < 1:
        raise QueryError(f"n must be at least 1, got {n}")

    rows = df[df["year"] == year]
    return rows.sort_values(column, ascending=False).head(n).reset_index(drop=True)


def change_between(
    df: pd.DataFrame, from_year: int, to_year: int, *, column: str = "total"
) -> pd.DataFrame:
    """Compare each ministry's ``column`` between two years.

    Returns one row per ministry that has data in BOTH years, with the columns
    ``ministry, from_value, to_value, change, pct_change``: ``change = to_value - from_value`` and
    ``pct_change`` is that change as a percentage of ``from_value``. Sorted by ``pct_change``
    (largest first), then by ``ministry``.

    Raises ``QueryError`` for a year that isn't in the data, or if ``from_year == to_year``.
    """
    _check_year(df, from_year)
    _check_year(df, to_year)
    if from_year == to_year:
        raise QueryError(f"pick two different years (both were {from_year})")

    before = df[df["year"] == from_year][["ministry", column]]
    after = df[df["year"] == to_year][["ministry", column]]
    before = before.rename(columns={column: "from_value"})
    after = after.rename(columns={column: "to_value"})

    result = before.merge(after, on="ministry")
    result["change"] = result["to_value"] - result["from_value"]
    result["pct_change"] = result["change"] / result["from_value"] * 100

    result = result.sort_values(["pct_change", "ministry"], ascending=[False, True])
    return result.reset_index(drop=True)


def to_real_terms(df: pd.DataFrame, facts: pd.DataFrame, base_year: int = 2024) -> pd.DataFrame:
    """Return a copy of ``df`` with ``recurrent_real``, ``capital_real`` and ``total_real`` added.

    Real terms remove inflation, expressing every amount in ``base_year`` prices:
    ``amount_real = amount * cpi_avg[base_year] / cpi_avg[year]``, using ``facts`` (from
    ``load_year_facts``). Raises ``DataValidationError`` (mentioning "cpi") if a year in ``df`` or
    the ``base_year`` has no ``cpi_avg`` in ``facts``.
    """
    cpi = dict(zip(facts["year"], facts["cpi_avg"], strict=True))
    if base_year not in cpi:
        raise DataValidationError(f"no cpi_avg for the base year {base_year}")
    missing = sorted(set(df["year"]) - set(cpi))
    if missing:
        years = ", ".join(str(y) for y in missing)
        raise DataValidationError(f"no cpi_avg for {years}")

    result = df.copy()
    factor = cpi[base_year] / result["year"].map(cpi)
    for col in ("recurrent", "capital", "total"):
        result[f"{col}_real"] = result[col] * factor
    return result


def share_of_total(df: pd.DataFrame, year: int, facts: pd.DataFrame) -> pd.DataFrame:
    """What fraction of the whole federal budget did each ministry get in ``year``?

    Returns columns ``ministry, total, share``, where ``share = total / total_budget`` for that
    year (from ``facts``), as a fraction (0.08 means 8%). Sorted by ``share``, largest first, with
    a fresh index. Raises ``QueryError`` if ``year`` isn't in ``df``, and ``DataValidationError``
    (mentioning "total_budget") if ``facts`` has no row for ``year``.
    """
    _check_year(df, year)
    budget = facts[facts["year"] == year]["total_budget"]
    if budget.empty:
        raise DataValidationError(f"no total_budget for {year}")

    result = df[df["year"] == year][["ministry", "total"]].copy()
    result["share"] = result["total"] / budget.item()
    return result.sort_values("share", ascending=False).reset_index(drop=True)


def capital_vs_recurrent(df: pd.DataFrame, year: int) -> pd.DataFrame:
    """How much of each ministry's money in ``year`` is for building things (capital)?

    Returns columns ``ministry, recurrent, capital, capital_share``, where
    ``capital_share = capital / total``. Sorted by ``capital_share``, largest first, with a fresh
    index. Raises ``QueryError`` if ``year`` isn't in ``df``.
    """
    _check_year(df, year)
    rows = df[df["year"] == year]
    result = rows[["ministry", "recurrent", "capital"]].copy()
    result["capital_share"] = rows["capital"] / rows["total"]
    return result.sort_values("capital_share", ascending=False).reset_index(drop=True)


def _check_year(df: pd.DataFrame, year: int) -> None:
    """Raise ``QueryError`` if ``year`` has no rows, naming the years that do."""
    years = sorted(df["year"].unique())
    if year not in years:
        available = ", ".join(str(y) for y in years)
        raise QueryError(f"no data for {year} (available: {available})")
