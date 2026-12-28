"""Load the budget CSVs into pandas DataFrames, and refuse files that are wrong."""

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
    """
    df = _read_csv(path, BUDGET_COLUMNS)
    for column in ("year", "recurrent", "capital", "total"):
        df[column] = _to_numbers(df[column], whole=True)

    for column in ("recurrent", "capital", "total"):
        if (df[column] < 0).any():
            raise DataValidationError(f"{path.name}: {column} has a negative amount")
    if (df["total"] <= 0).any():
        raise DataValidationError(f"{path.name}: every total must be greater than zero")

    wrong_total = df["total"] != df["recurrent"] + df["capital"]
    if wrong_total.any():
        row = df[wrong_total].iloc[0]
        raise DataValidationError(
            f"{path.name}: total for {row['ministry']} ({row['year']}) is not recurrent + capital"
        )

    repeated = df.duplicated(subset=["year", "ministry"])
    if repeated.any():
        row = df[repeated].iloc[0]
        raise DataValidationError(
            f"{path.name}: duplicate row for {row['ministry']} in {row['year']}"
        )

    return df


def load_year_facts(path: Path) -> pd.DataFrame:
    """Read the one-row-per-year facts CSV (price index and whole-budget total) and check it.

    Returns a DataFrame with exactly ``YEAR_FACTS_COLUMNS``: ``year`` and ``total_budget`` as
    ``int64``, ``cpi_avg`` as ``float64``. Raises ``DataValidationError`` for a missing file or
    column, a value that isn't a number, a ``cpi_avg`` that isn't above zero ("cpi"), or a
    repeated year ("duplicate").
    """
    df = _read_csv(path, YEAR_FACTS_COLUMNS)
    df["year"] = _to_numbers(df["year"], whole=True)
    df["cpi_avg"] = _to_numbers(df["cpi_avg"], whole=False)
    df["total_budget"] = _to_numbers(df["total_budget"], whole=True)

    if (df["cpi_avg"] <= 0).any():
        raise DataValidationError(f"{path.name}: every cpi_avg must be above zero")
    if df.duplicated(subset=["year"]).any():
        raise DataValidationError(f"{path.name}: duplicate year")
    return df


def _read_csv(path: Path, columns: tuple[str, ...]) -> pd.DataFrame:
    """Read ``path`` as text, check it has ``columns`` and at least one row, and tidy the text."""
    if not path.is_file():
        raise DataValidationError(f"File not found: {path}")

    df = _read_text_table(path)

    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise DataValidationError(f"{path.name}: missing column(s): {', '.join(missing)}")
    if df.empty:
        raise DataValidationError(f"{path.name} has no rows")

    df = df[list(columns)].copy()  # only the expected columns, in the expected order
    for column in columns:
        df[column] = df[column].str.strip()  # remove spaces at both ends of every cell
    return df


def _read_text_table(path: Path) -> pd.DataFrame:
    """Read every cell as text. UTF-8 first (with or without Excel's BOM), then cp1252, which is
    what Excel's default "CSV (Comma delimited)" writes. Reading problems become a
    ``DataValidationError``, so the CLI prints one clear line instead of a traceback."""
    try:
        try:
            return pd.read_csv(path, encoding="utf-8-sig", dtype=str)
        except UnicodeDecodeError:
            return pd.read_csv(path, encoding="cp1252", dtype=str)
    except pd.errors.EmptyDataError:
        raise DataValidationError(f"{path.name} is empty") from None
    except pd.errors.ParserError as error:
        raise DataValidationError(
            f"{path.name} is not a valid CSV ({error}). "
            'If an amount has commas, put it in quotes: "1,200,000".'
        ) from None
    except UnicodeDecodeError:
        raise DataValidationError(f"{path.name} is not UTF-8 or cp1252 text") from None
    except OSError as error:
        raise DataValidationError(
            f"could not read {path.name} ({error}). Is it open in another program?"
        ) from None


def _to_numbers(values: pd.Series, *, whole: bool) -> pd.Series:
    """Turn a column of text into numbers, or say exactly which cell isn't one."""
    numbers = pd.to_numeric(values.str.replace(",", ""), errors="coerce")

    bad = numbers.isna()
    if whole:
        bad = bad | (numbers % 1 != 0)  # amounts are whole naira, so 250.5 is a mistake
    if bad.any():
        position = int(bad.to_numpy().argmax())  # where the first bad cell is
        kind = "a whole number" if whole else "a number"
        raise DataValidationError(
            f"{values.name}: {values.iloc[position]!r} is not {kind} "
            f"(row {position + 2} of the file)"
        )
    return numbers.astype("int64") if whole else numbers.astype("float64")
