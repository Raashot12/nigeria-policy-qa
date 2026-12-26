"""Draw the budget as charts.

YOUR TASK (Stage 2, Task 6): implement ``top_n_bar`` and ``ministry_trend`` until every test in
``tests/unit/analysis/test_plots.py`` passes. Run them with:

    uv run pytest tests/unit/analysis/test_plots.py -v

Each function returns a matplotlib ``Figure`` and never shows it: the caller decides whether to
display it (a notebook, the Stage 4 app) or save it to a file. Amounts are drawn in billions of
naira, and every amount axis starts at zero, so bar lengths can be compared honestly.
"""

import pandas as pd
from matplotlib.figure import Figure

from policy_qa.analysis.budget import top_n  # noqa: F401  (you will need these)
from policy_qa.core.exceptions import DataValidationError, QueryError  # noqa: F401

BILLION = 1_000_000_000


def top_n_bar(df: pd.DataFrame, year: int, n: int = 10, *, real: bool = False) -> Figure:
    """Horizontal bars of the ``n`` largest ministries in ``year``, the largest at the top.

    Draws ``total`` (or ``total_real`` when ``real`` is true) in billions. The x label is
    "billion naira" (or "billion naira, 2024 prices") and the title contains the year.
    ``real=True`` on data without ``total_real`` raises ``DataValidationError`` telling you to
    call ``to_real_terms`` first; an unknown year raises ``QueryError``.
    """
    raise NotImplementedError("Task 6: implement top_n_bar")


def ministry_trend(df: pd.DataFrame, ministry: str, *, real: bool = False) -> Figure:
    """One bar per year for ``ministry``, oldest first, skipping years it has no row for.

    Draws ``total`` (or ``total_real``) in billions; the y label is "billion naira" (or
    "billion naira, 2024 prices") and the title contains the ministry. An unknown ministry
    raises ``QueryError`` naming it; ``real=True`` without ``total_real`` raises
    ``DataValidationError`` as in ``top_n_bar``.
    """
    raise NotImplementedError("Task 6: implement ministry_trend")
