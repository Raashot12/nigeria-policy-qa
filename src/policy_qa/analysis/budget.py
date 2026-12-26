"""Answer questions about the budget: who gets the most, what changed, and what it's really worth.

YOUR TASK (Stage 2, Task 4): implement ``top_n``, ``change_between`` and ``to_real_terms`` until
every test in ``tests/unit/analysis/test_budget.py`` passes. Run them with:

    uv run pytest tests/unit/analysis/test_budget.py -v

Every function takes a DataFrame and returns a NEW DataFrame. None of them prints anything or
changes the DataFrame it was given.
"""

import pandas as pd

from policy_qa.core.exceptions import DataValidationError, QueryError  # noqa: F401  (you will need them)


def top_n(df: pd.DataFrame, year: int, n: int = 10, *, column: str = "total") -> pd.DataFrame:
    """Return the ``n`` ministries with the largest ``column`` in ``year``, largest first.

    The result keeps all the original columns and has a fresh index (0, 1, 2, ...).
    Raises ``QueryError`` if ``year`` isn't in the data (the message names the year and lists the
    years that are), or if ``n`` is less than 1.
    """
    raise NotImplementedError("Task 4: implement top_n")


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
    raise NotImplementedError("Task 4: implement change_between")


def to_real_terms(df: pd.DataFrame, facts: pd.DataFrame, base_year: int = 2024) -> pd.DataFrame:
    """Return a copy of ``df`` with ``recurrent_real``, ``capital_real`` and ``total_real`` added.

    Real terms remove inflation, expressing every amount in ``base_year`` prices:
    ``amount_real = amount * cpi_avg[base_year] / cpi_avg[year]``, using ``facts`` (from
    ``load_year_facts``). Raises ``DataValidationError`` (mentioning "cpi") if a year in ``df`` or
    the ``base_year`` has no ``cpi_avg`` in ``facts``.
    """
    raise NotImplementedError("Task 4: implement to_real_terms")
