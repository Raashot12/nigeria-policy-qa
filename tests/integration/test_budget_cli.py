"""End-to-end tests of `policy-qa budget top` and `policy-qa budget change`.

Each test points ``POLICY_QA_DATA_DIR`` at a temporary folder holding the small sample CSVs under
the real curated file names, so the commands run exactly as they would on the real data.
"""

import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from policy_qa.cli import app
from policy_qa.config import get_settings
from policy_qa.pipeline import BUDGET_FILE, YEAR_FACTS_FILE

runner = CliRunner()


@pytest.fixture
def data_dir(
    tmp_path: Path,
    budget_csv_path: Path,
    year_facts_csv_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Path]:
    curated = tmp_path / "curated"
    curated.mkdir()
    shutil.copy(budget_csv_path, curated / BUDGET_FILE)
    shutil.copy(year_facts_csv_path, curated / YEAR_FACTS_FILE)
    monkeypatch.setenv("POLICY_QA_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


# --- budget top ---------------------------------------------------------------------------------


def test_budget_top(data_dir: Path) -> None:
    result = runner.invoke(app, ["budget", "top", "--year", "2026", "--n", "2"])
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[0] == "Top 2 ministries, 2026 (billion naira)"
    assert lines[1].startswith("  1. Education") and lines[1].endswith("400.0")
    assert lines[2].startswith("  2. Health") and lines[2].endswith("300.0")
    assert len(lines) == 3


def test_budget_top_real(data_dir: Path) -> None:
    result = runner.invoke(app, ["budget", "top", "--year", "2026", "--n", "1", "--real"])
    assert result.exit_code == 0, result.output
    assert "Top 1 ministries, 2026 (billion naira, 2024 prices)" in result.output
    assert result.output.splitlines()[1].endswith("266.7")  # 400 bn x 100/150


def test_budget_top_unknown_year(data_dir: Path) -> None:  # Review Focus 4
    result = runner.invoke(app, ["budget", "top", "--year", "2023"])
    assert result.exit_code == 1
    assert "Error: no data for 2023 (available: 2024, 2025, 2026)" in result.output
    assert "Traceback" not in result.output


# --- budget change ------------------------------------------------------------------------------


def test_budget_change(data_dir: Path) -> None:
    result = runner.invoke(app, ["budget", "change", "--from", "2024", "--to", "2026"])
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[0] == "Change 2024 -> 2026 (billion naira)"
    assert lines[1].startswith("Health") and lines[1].endswith("+100.0%")
    assert lines[2].startswith("Education") and "300.0 ->" in lines[2]
    assert lines[2].endswith("+33.3%")


def test_budget_change_real_shows_the_cut(data_dir: Path) -> None:
    result = runner.invoke(app, ["budget", "change", "--from", "2024", "--to", "2026", "--real"])
    assert result.exit_code == 0, result.output
    assert "(billion naira, 2024 prices)" in result.output
    education = next(line for line in result.output.splitlines() if "Education" in line)
    assert education.endswith("-11.1%")


def test_budget_change_same_year(data_dir: Path) -> None:
    result = runner.invoke(app, ["budget", "change", "--from", "2025", "--to", "2025"])
    assert result.exit_code == 1
    assert "Error:" in result.output


# --- errors and output --------------------------------------------------------------------------


def test_missing_curated_file(data_dir: Path) -> None:
    (data_dir / "curated" / YEAR_FACTS_FILE).unlink()
    result = runner.invoke(app, ["budget", "top", "--year", "2026"])
    assert result.exit_code == 1
    assert "Error:" in result.output
    assert "Traceback" not in result.output


def test_unreadable_curated_file(data_dir: Path) -> None:
    """A broken CSV (here: empty) gives one clear error line and exit code 1, not a traceback."""
    (data_dir / "curated" / BUDGET_FILE).write_bytes(b"")
    result = runner.invoke(app, ["budget", "top", "--year", "2026"])
    assert result.exit_code == 1
    assert result.output.startswith("Error:")
    assert "Traceback" not in result.output


@pytest.mark.parametrize(
    "args",
    [
        ["budget", "top", "--year", "2026"],
        ["budget", "top", "--year", "2026", "--real"],
        ["budget", "change", "--from", "2024", "--to", "2026", "--real"],
        ["budget", "top", "--year", "2023"],
    ],
)
def test_output_is_ascii(data_dir: Path, args: list[str]) -> None:  # Review Focus 5
    """Plain ASCII prints on every terminal, including old Windows consoles (no naira sign)."""
    assert runner.invoke(app, args).output.isascii()


def test_budget_top_heading_counts_what_is_listed(data_dir: Path) -> None:
    result = runner.invoke(app, ["budget", "top", "--year", "2026", "--n", "20"])
    assert result.output.splitlines()[0] == "Top 3 ministries, 2026 (billion naira)"
