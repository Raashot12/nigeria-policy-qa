"""Load the budget CSVs into pandas DataFrames, and refuse files that are wrong.

YOUR TASK (Stage 2, Task 2): implement ``load_budget`` and ``load_year_facts`` until every
test in ``tests/unit/ingest/test_tabular.py`` passes. Run them with:

    uv run pytest tests/unit/ingest/test_tabular.py -v
"""

from pathlib import Path

import pandas as pd

from policy_qa.core.exceptions import DataValidationError  # noqa: F401  (you will need it)

# The columns each file must have, in this order.
BUDGET_COLUMNS = (
    "year",
    "ministry",
    "ministry_as_published",
    "recurrent",
    "capital",
    "total",
    "source",
)
YEAR_FACTS_COLUMNS = ("year", "cpi_avg", "total_budget", "source")


def load_budget(path: Path) -> pd.DataFrame:
    """Read the budget-by-ministry CSV and check it, so later code can trust every row.

    Returns a DataFrame with exactly ``BUDGET_COLUMNS``. ``year``, ``recurrent``, ``capital``
    and ``total`` are whole numbers (``int64``); text columns have no spaces at either end.

    Raises ``DataValidationError``, with a message naming the problem, when:
    - the file doesn't exist ("not found");
    - a column is missing ("missing column ...");
    - a number column holds something that isn't a number (name the column and the row);
    - an amount is negative ("negative"), or a total is zero ("greater than zero");
    - ``total`` isn't ``recurrent + capital`` ("total");
    - the same ministry appears twice in one year ("duplicate");
    - the file has a header but no rows ("no rows").

    Hint: ``pd.read_csv(path, encoding="utf-8-sig", dtype=str)`` reads every cell as text (so
    YOU decide how to convert it) and copes with Excel's invisible BOM. Numbers may contain
    commas ("1,200,000"): remove them, then use ``pd.to_numeric(..., errors="coerce")``, which
    turns anything that isn't a number into ``NaN`` so you can find the bad row.
    """
    raise NotImplementedError("Task 2: implement load_budget")


def load_year_facts(path: Path) -> pd.DataFrame:
    """Read the one-row-per-year facts CSV (price index and whole-budget total) and check it.

    Returns a DataFrame with exactly ``YEAR_FACTS_COLUMNS``: ``year`` and ``total_budget`` as
    ``int64``, ``cpi_avg`` as ``float64``. Raises ``DataValidationError`` for a missing file or
    column, a value that isn't a number, a ``cpi_avg`` that isn't above zero ("cpi"), or a
    repeated year ("duplicate").
    """
    raise NotImplementedError("Task 2: implement load_year_facts")
