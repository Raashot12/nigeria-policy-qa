"""Spec tests for loading the budget CSVs. Together, they define "correct" for Stage 2, Task 2."""

from pathlib import Path

import pytest

from policy_qa.core.exceptions import DataValidationError
from policy_qa.ingest.tabular import (
    BUDGET_COLUMNS,
    YEAR_FACTS_COLUMNS,
    load_budget,
    load_year_facts,
)

HEADER = "year,ministry,ministry_as_published,recurrent,capital,total,source"
GOOD_ROW = "2026,Education,Federal Ministry of Education,250,150,400,test-2026"


def write_csv(tmp_path: Path, *lines: str) -> Path:
    """Write a tiny CSV for one test and return its path."""
    p = tmp_path / "budget.csv"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


# --- the good case ----------------------------------------------------------------------------


def test_loads_the_sample(budget_csv_path: Path) -> None:
    df = load_budget(budget_csv_path)
    assert list(df.columns) == list(BUDGET_COLUMNS)
    assert len(df) == 8
    for column in ("year", "recurrent", "capital", "total"):
        assert df[column].dtype == "int64", column
    row = df[(df["year"] == 2026) & (df["ministry"] == "Education")]
    assert row["total"].item() == 400_000_000_000


# --- files that must be refused, with a message that says why ---------------------------------


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DataValidationError, match="not found"):
        load_budget(tmp_path / "nope.csv")


def test_missing_column(tmp_path: Path) -> None:
    p = write_csv(
        tmp_path,
        "year,ministry,ministry_as_published,recurrent,total,source",
        "2026,Education,Federal Ministry of Education,250,400,test-2026",
    )
    with pytest.raises(DataValidationError, match="missing column.*capital"):
        load_budget(p)


def test_text_in_a_number_column(tmp_path: Path) -> None:
    p = write_csv(tmp_path, HEADER, "2026,Education,Federal Ministry of Education,250,12bn,400,x")
    with pytest.raises(DataValidationError, match="capital.*row"):
        load_budget(p)


def test_negative_amount(tmp_path: Path) -> None:
    p = write_csv(tmp_path, HEADER, "2026,Education,Federal Ministry of Education,405,-5,400,x")
    with pytest.raises(DataValidationError, match="negative"):
        load_budget(p)


def test_total_must_be_recurrent_plus_capital(tmp_path: Path) -> None:
    p = write_csv(tmp_path, HEADER, "2026,Education,Federal Ministry of Education,250,150,999,x")
    with pytest.raises(DataValidationError, match="total"):
        load_budget(p)


def test_zero_total(tmp_path: Path) -> None:
    """A ministry with no money that year should have no row, not a row of zeros."""
    p = write_csv(tmp_path, HEADER, "2026,Education,Federal Ministry of Education,0,0,0,x")
    with pytest.raises(DataValidationError, match="greater than zero"):
        load_budget(p)


def test_duplicate_ministry_in_one_year(tmp_path: Path) -> None:
    p = write_csv(tmp_path, HEADER, GOOD_ROW, GOOD_ROW)
    with pytest.raises(DataValidationError, match="duplicate"):
        load_budget(p)


def test_header_only(tmp_path: Path) -> None:
    p = write_csv(tmp_path, HEADER)
    with pytest.raises(DataValidationError, match="no rows"):
        load_budget(p)


# --- real-world quirks that must NOT break loading (Review Focus 1-3) -------------------------


def test_excel_bom_is_accepted(tmp_path: Path, budget_csv_path: Path) -> None:
    """Excel on Windows adds an invisible BOM, so the first column would read as '\\ufeffyear'."""
    p = tmp_path / "bom.csv"
    p.write_bytes(b"\xef\xbb\xbf" + budget_csv_path.read_bytes())
    assert len(load_budget(p)) == 8


def test_thousands_separators_are_accepted(tmp_path: Path) -> None:
    p = write_csv(
        tmp_path,
        HEADER,
        '2026,Education,Federal Ministry of Education,"250,000","150,000","400,000",x',
    )
    df = load_budget(p)
    assert df["total"].item() == 400_000
    assert df["total"].dtype == "int64"


def test_ministry_names_are_stripped(tmp_path: Path) -> None:
    """'Health ' and 'Health' are the same ministry, so together they are a duplicate."""
    p = write_csv(
        tmp_path,
        HEADER,
        "2026,Health ,Federal Ministry of Health,1,1,2,x",
        "2026,Health,Federal Ministry of Health,1,1,2,x",
    )
    with pytest.raises(DataValidationError, match="duplicate"):
        load_budget(p)


def test_stripped_names_come_back_clean(tmp_path: Path) -> None:
    p = write_csv(tmp_path, HEADER, "2026,  Education  ,Federal Ministry of Education,1,1,2,x")
    assert load_budget(p)["ministry"].item() == "Education"


# --- year facts -------------------------------------------------------------------------------


def test_loads_year_facts(year_facts_csv_path: Path) -> None:
    facts = load_year_facts(year_facts_csv_path)
    assert list(facts.columns) == list(YEAR_FACTS_COLUMNS)
    assert facts["year"].dtype == "int64"
    assert facts["total_budget"].dtype == "int64"
    assert facts["cpi_avg"].dtype == "float64"
    assert facts.set_index("year").loc[2026, "cpi_avg"] == 150.0


def test_year_facts_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DataValidationError, match="not found"):
        load_year_facts(tmp_path / "nope.csv")


def test_year_facts_rejects_non_positive_cpi(tmp_path: Path) -> None:
    p = tmp_path / "facts.csv"
    p.write_text("year,cpi_avg,total_budget,source\n2026,0,5000,x\n", encoding="utf-8")
    with pytest.raises(DataValidationError, match="cpi"):
        load_year_facts(p)


def test_year_facts_rejects_a_repeated_year(tmp_path: Path) -> None:
    p = tmp_path / "facts.csv"
    p.write_text(
        "year,cpi_avg,total_budget,source\n2026,150,5000,x\n2026,151,5000,y\n", encoding="utf-8"
    )
    with pytest.raises(DataValidationError, match="duplicate"):
        load_year_facts(p)


# --- files Windows and Excel produce (final review) ---------------------------------------------


def test_file_that_cannot_be_opened(budget_csv_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A CSV that is open in Excel is locked on Windows: say so instead of crashing."""

    def locked(*args: object, **kwargs: object) -> None:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr("policy_qa.ingest.tabular.pd.read_csv", locked)
    with pytest.raises(DataValidationError, match="could not read"):
        load_budget(budget_csv_path)


def test_unquoted_thousands_separators(tmp_path: Path) -> None:
    """1,200,000 without quotes splits into extra columns: refuse it with a clear message."""
    p = write_csv(
        tmp_path, HEADER, GOOD_ROW, "2026,Health,Federal Ministry of Health,1,000,0,1,000,t"
    )
    with pytest.raises(DataValidationError, match="not a valid CSV"):
        load_budget(p)


def test_excel_ansi_save_is_accepted(tmp_path: Path) -> None:
    """Excel's default "CSV (Comma delimited)" is cp1252, so a curly apostrophe isn't UTF-8."""
    p = tmp_path / "budget.csv"
    row = "2026,Women\u2019s Affairs,Federal Ministry of Women\u2019s Affairs,250,150,400,test-2026"
    p.write_bytes(f"{HEADER}\n{row}\n".encode("cp1252"))
    df = load_budget(p)
    assert df["ministry"].item() == "Women\u2019s Affairs"


def test_zero_byte_file(tmp_path: Path) -> None:
    p = tmp_path / "budget.csv"
    p.write_bytes(b"")
    with pytest.raises(DataValidationError, match="empty"):
        load_budget(p)
