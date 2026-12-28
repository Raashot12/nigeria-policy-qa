"""Draw the budget as charts.

Each function returns a matplotlib ``Figure`` and never shows it: the caller decides whether to
display it (a notebook, the Stage 4 app) or save it to a file. Amounts are drawn in billions of
naira, and every amount axis starts at zero, so bar lengths can be compared honestly.
"""

import pandas as pd
from matplotlib.figure import Figure

from policy_qa.analysis.budget import top_n
from policy_qa.core.exceptions import DataValidationError, QueryError

BILLION = 1_000_000_000


def top_n_bar(df: pd.DataFrame, year: int, n: int = 10, *, real: bool = False) -> Figure:
    """Horizontal bars of the ``n`` largest ministries in ``year``, the largest at the top.

    Draws ``total`` (or ``total_real`` when ``real`` is true) in billions. The x label is
    "billion naira" (or "billion naira, 2024 prices") and the title contains the year.
    ``real=True`` on data without ``total_real`` raises ``DataValidationError`` telling you to
    call ``to_real_terms`` first; an unknown year raises ``QueryError``.
    """
    column = _amount_column(df, real)
    rows = top_n(df, year, n, column=column).iloc[::-1]  # barh draws from the bottom up

    fig = Figure(layout="constrained")
    ax = fig.subplots()
    ax.barh(rows["ministry"], rows[column] / BILLION)
    ax.set_xlim(left=0)
    ax.set_xlabel(_amount_label(real))
    ax.set_title(f"Largest budgets among the 15 sector ministries, {year}")
    return fig


def ministry_trend(df: pd.DataFrame, ministry: str, *, real: bool = False) -> Figure:
    """One bar per year for ``ministry``, oldest first, skipping years it has no row for.

    Draws ``total`` (or ``total_real``) in billions; the y label is "billion naira" (or
    "billion naira, 2024 prices") and the title contains the ministry. An unknown ministry
    raises ``QueryError`` naming it; ``real=True`` without ``total_real`` raises
    ``DataValidationError`` as in ``top_n_bar``.
    """
    column = _amount_column(df, real)
    rows = df[df["ministry"] == ministry].sort_values("year")
    if rows.empty:
        available = ", ".join(sorted(df["ministry"].unique()))
        raise QueryError(f"no ministry named {ministry!r} (available: {available})")

    fig = Figure(layout="constrained")
    ax = fig.subplots()
    ax.bar(rows["year"].astype(str), rows[column] / BILLION)
    ax.set_ylim(bottom=0)
    ax.set_ylabel(_amount_label(real))
    ax.set_title(f"{ministry}: budget by year")
    return fig


def _amount_column(df: pd.DataFrame, real: bool) -> str:
    """The column to draw: ``total``, or ``total_real`` if it exists and ``real`` is true."""
    if not real:
        return "total"
    if "total_real" not in df.columns:
        raise DataValidationError("real=True needs real-terms columns: call to_real_terms first")
    return "total_real"


def _amount_label(real: bool) -> str:
    return "billion naira, 2024 prices" if real else "billion naira"
