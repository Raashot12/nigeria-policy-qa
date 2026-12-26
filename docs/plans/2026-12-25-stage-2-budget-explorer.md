# Stage 2 (Budget Explorer) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Mixed ownership (as in Stage 1):** tasks marked **[Claude]** are implemented by Claude. Tasks marked **[You]** are implemented by the project owner. For those, Claude does only the steps labelled *(Claude)*: spec tests and a stub that raises `NotImplementedError`, on the task branch. The owner implements, guided step by step, and Claude merges once all checks are green. **Claude must not write the implementation of a [You] task unless the owner explicitly asks.**

**Goal:** A verified 2024–2026 dataset of federal budget allocations by ministry, `policy_qa` functions that load, validate, analyse (nominal and real terms) and chart it, `policy-qa budget top|change` commands, and a notebook on GitHub that tells the story.

**Architecture:** Two curated CSVs in `data/curated/` (committed). `ingest/tabular.py` turns them into validated pandas DataFrames; `analysis/budget.py` holds pure DataFrame-in, DataFrame-out functions; `analysis/plots.py` returns matplotlib `Figure`s. `pipeline.py` and `cli.py` stay thin. A one-off `scripts/extract_budget_tables.py` (outside the package) builds the CSVs from the source PDFs.

**Tech Stack:** Python 3.12, uv, pandas, matplotlib, Jupyter, pdfplumber (dev only), pytest, ruff, mypy (+ pandas-stubs), import-linter, Typer.

**Spec:** `docs/design/2026-12-25-stage-2-budget-explorer-design.md` (parent: `docs/design/2026-12-01-architecture-design.md`)

## Global Constraints

- Everything in Stage 1's Global Constraints still holds: Python ≥ 3.12, `uv` only, layers enforced by `lint-imports`, ruff line length 100, a branch per task, merge only when `uv run pytest` (coverage ≥ 85%), `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy src` and `uv run lint-imports` all pass, Claude's commit trailer `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Amounts are stored as **whole naira** (`int64`), never millions or billions. Charts and CLI output display **billions of naira**.
- Only **approved** figures from the **original Appropriation Act** of each year (no supplementaries, never proposals).
- Real terms: `amount_real = amount × cpi_avg[base_year] / cpi_avg[year]`, `base_year = 2024`.
- A ministry absent in a year has **no row** for that year, never a zero row; `total` must be > 0.
- `analysis/` and `ingest/` functions never print, never call `plt.show()`, and never mutate their input DataFrames.
- Plot functions return a `matplotlib.figure.Figure`; bar axes start at zero; every chart states units and the basis (`billion naira` or `billion naira, 2024 prices`).
- Errors: bad or missing data files raise `DataValidationError`; requests that don't match the data (unknown year/ministry, `n < 1`) raise `QueryError`. Both are `PolicyQAError`s, so the CLI prints `Error: …` and exits 1.
- CLI output is **ASCII only** (`->`, not `→`; `naira`, not `₦`) so it never crashes on a cp1252 Windows console.
- The notebook imports every calculation from `policy_qa`; it is committed with outputs and not executed in CI; `notebooks/` is excluded from ruff.

## Review Focus

1. **A CSV re-saved from Excel on Windows** starts with a UTF-8 BOM, so the first column reads as `\ufeffyear`. It must still load (not fail with "missing column year"). → test in Task 2.
2. **Amounts written with thousands separators** (`"1,200,000,000"`, as Excel or a person may write them) must load as numbers. → test in Task 2.
3. **Stray spaces in a ministry name** (`"Health "`) must not create a second ministry or dodge the duplicate check. → test in Task 2.
4. **A year or ministry that isn't in the data** (`--year 2023`, a misspelt ministry) must give `Error: no data for 2023 (available: 2024, 2025, 2026)` and exit 1, not a traceback or an empty table. → tests in Tasks 4, 6 and 7.
5. **Running the CLI on a cp1252 Windows console**: output must be plain ASCII. → test in Task 7.

---

## File Map

| File | Owner | Responsibility |
|---|---|---|
| `pyproject.toml`, `uv.lock` | Claude | Dependencies; exclude `notebooks/` from ruff |
| `src/policy_qa/core/exceptions.py` | Claude | `DataValidationError`; widen `QueryError`'s docstring to "a request that doesn't match the data" |
| `tests/fixtures/budget_sample.csv`, `tests/fixtures/year_facts_sample.csv`, `tests/conftest.py` | Claude | Tiny data with known answers; `Agg` backend |
| `src/policy_qa/ingest/tabular.py` | **You** | `load_budget`, `load_year_facts` |
| `scripts/extract_budget_tables.py` | Claude | One-off PDF table extraction with consistency checks |
| `data/curated/fg_budget_by_ministry_2024_2026.csv`, `data/curated/year_facts.csv`, `data/README.md` | Claude (you verify) | The dataset and its provenance |
| `docs/learning-notes/stage-2-data-check.md` | Claude lists rows, **You** tick | Verification checklist |
| `src/policy_qa/analysis/budget.py` | **You** | `top_n`, `change_between`, `to_real_terms`, `share_of_total`, `capital_vs_recurrent` |
| `src/policy_qa/analysis/plots.py` | **You** | `top_n_bar`, `ministry_trend` |
| `src/policy_qa/pipeline.py`, `src/policy_qa/cli.py` | Claude | `budget top`, `budget change` |
| `notebooks/stage-2-budget-explorer.ipynb` | **You** (Claude outlines) | The story |
| `README.md`, `docs/learning-notes/stage-2.md` | Claude / **You** | Demo and learning note |

### Shared test data (Task 1) and its known answers

`tests/fixtures/budget_sample.csv` (amounts in naira; `bn` below = billion):

| year | ministry | recurrent | capital | total |
|---|---|---|---|---|
| 2024 | Education | 200 bn | 100 bn | 300 bn |
| 2024 | Health | 100 bn | 50 bn | 150 bn |
| 2025 | Education | 220 bn | 80 bn | 300 bn |
| 2025 | Health | 120 bn | 80 bn | 200 bn |
| 2025 | Livestock | 30 bn | 20 bn | 50 bn |
| 2026 | Education | 250 bn | 150 bn | 400 bn |
| 2026 | Health | 150 bn | 150 bn | 300 bn |
| 2026 | Livestock | 40 bn | 60 bn | 100 bn |

`ministry_as_published` for Health is "Federal Ministry of Health" in 2024 and "Federal Ministry of Health and Social Welfare" in 2025–2026 (a rename); `source` is `test-<year>`. Livestock has no 2024 row (created in 2025).

`tests/fixtures/year_facts_sample.csv`: `cpi_avg` 100.0 / 125.0 / 150.0 and `total_budget` 3,000 bn / 4,000 bn / 5,000 bn for 2024 / 2025 / 2026.

Known answers used throughout: top 2 in 2026 = Education 400 bn, Health 300 bn. 2024→2026 nominal: Education +100 bn (+33.33%), Health +150 bn (+100%), Livestock excluded. In 2024 prices, 2026 Education = 266.67 bn (−11.11% vs 2024) and Health = 200 bn (+33.33%). 2026 shares of the whole budget: Education 0.08, Health 0.06, Livestock 0.02. 2026 capital share: Livestock 0.6, Health 0.5, Education 0.375.

---

### Task 1 [Claude]: Dependencies, errors and shared test data

**Files:** Modify `pyproject.toml`, `uv.lock`, `src/policy_qa/core/exceptions.py`, `tests/conftest.py` · Create `tests/fixtures/budget_sample.csv`, `tests/fixtures/year_facts_sample.csv` · Test `tests/unit/core/test_exceptions.py`

**Interfaces — Produces:** `DataValidationError(PolicyQAError)`; fixtures `budget_csv_path: Path`, `year_facts_csv_path: Path`; matplotlib uses `Agg` in tests.

- [ ] **Step 1: Write the failing test** `test_data_validation_error_is_a_policy_qa_error`: `issubclass(DataValidationError, PolicyQAError)`.
- [ ] **Step 2: Run** `uv run pytest tests/unit/core/test_exceptions.py -v`. Expected: FAIL (ImportError).
- [ ] **Step 3: Implement.** Add `DataValidationError` to `core/exceptions.py`; widen `QueryError`'s docstring. `uv add pandas matplotlib`; `uv add --dev pandas-stubs jupyter ipykernel pdfplumber`. Add `"notebooks"` to ruff `extend-exclude`. Create both fixture CSVs exactly as in "Shared test data". In `tests/conftest.py`: `matplotlib.use("Agg")` at import time, plus the two path fixtures.
- [ ] **Step 4: Run** all five checks. Expected: all pass.
- [ ] **Step 5: Commit** on `feat/stage2-setup`, merge: `chore: add pandas, matplotlib and Stage 2 test data`.

---

### Task 2 [You]: Load and validate the CSVs (`ingest/tabular.py`)

**Files:** Create `src/policy_qa/ingest/tabular.py` · Test `tests/unit/ingest/test_tabular.py`

**Interfaces:**
- Consumes: `DataValidationError` (Task 1).
- Produces:
  - `BUDGET_COLUMNS = ("year", "ministry", "ministry_as_published", "recurrent", "capital", "total", "source")`
  - `YEAR_FACTS_COLUMNS = ("year", "cpi_avg", "total_budget", "source")`
  - `load_budget(path: Path) -> pd.DataFrame`: columns exactly `BUDGET_COLUMNS`; `year`, `recurrent`, `capital`, `total` are `int64`; text columns stripped of surrounding spaces.
  - `load_year_facts(path: Path) -> pd.DataFrame`: `year` `int64`, `cpi_avg` `float64`, `total_budget` `int64`.
  - Both raise `DataValidationError` with a message naming the problem and the column (and row where it applies).

- [ ] **Step 1 (Claude): Branch `feat/tabular`; spec tests + stub.** Each bad-input test writes a small CSV in `tmp_path` and checks `pytest.raises(DataValidationError, match=...)`:

```python
def test_loads_the_sample(budget_csv_path):
    df = load_budget(budget_csv_path)
    assert list(df.columns) == list(BUDGET_COLUMNS) and len(df) == 8
    assert df["total"].dtype == "int64" and df["year"].dtype == "int64"
    assert df.loc[(df.year == 2026) & (df.ministry == "Education"), "total"].item() == 400_000_000_000

# match= values: "not found" (missing file) · "missing column.*capital" (no capital column)
# "capital.*row" ("12bn" in capital) · "negative" (capital -5) · "total" (total != recurrent + capital)
# "duplicate" (two 2026/Education rows) · "no rows" (header only) · "greater than zero" (total 0)

def test_excel_bom_is_accepted(tmp_path, budget_csv_path):             # Review Focus 1
    p = tmp_path / "bom.csv"; p.write_bytes(b"\xef\xbb\xbf" + budget_csv_path.read_bytes())
    assert len(load_budget(p)) == 8

def test_thousands_separators_are_accepted(tmp_path): ...              # Review Focus 2
    # a row with "200,000,000,000","100,000,000,000","300,000,000,000" (quoted) loads as int64

def test_ministry_names_are_stripped(tmp_path): ...                    # Review Focus 3
    # "Health " and "Health" in the same year -> DataValidationError match "duplicate"

def test_loads_year_facts(year_facts_csv_path):
    f = load_year_facts(year_facts_csv_path)
    assert f.set_index("year").loc[2026, "cpi_avg"] == 150.0

def test_year_facts_rejects_non_positive_cpi(tmp_path): ...            # match "cpi"
```

- [ ] **Step 2: Run** `uv run pytest tests/unit/ingest/test_tabular.py -v`. Expected: FAIL (`NotImplementedError`). Claude commits `test(ingest): spec for CSV loading`.
- [ ] **Step 3 (You): Implement.** Approach: `pd.read_csv(path, encoding="utf-8-sig", thousands=",", dtype=str)`, strip text, check columns, convert numbers with `pd.to_numeric(errors="coerce")` to find the first bad row, then the value checks.
- [ ] **Step 4: Run** all five checks. Expected: pass.
- [ ] **Step 5: Commit** `feat(ingest): load and validate budget CSVs` and merge.

---

### Task 3 [Claude, You verify]: Build the real dataset

**Files:** Create `scripts/extract_budget_tables.py`, `data/curated/fg_budget_by_ministry_2024_2026.csv`, `data/curated/year_facts.csv`, `docs/learning-notes/stage-2-data-check.md` · Modify `data/README.md` (`data/curated/` is not git-ignored; only `data/raw/` and `data/processed/` are) · Test `tests/integration/test_curated_data.py`

**Interfaces — Consumes:** `load_budget`, `load_year_facts` (Task 2). **Produces:** the two curated CSVs, valid under Task 2's loaders.

- [ ] **Step 1: Write the failing integration test:** both curated files load; `set(df.year) == {2024, 2025, 2026}`; every year has exactly the 15 sector ministries of design §6.2; every `source` id in both files appears in `data/README.md`.
- [ ] **Step 2: Run** `uv run pytest tests/integration/test_curated_data.py -v`. Expected: FAIL (files missing).
- [ ] **Step 3: Get the sources** into `data/raw/` (git-ignored), following the design §6.1 rule: the original Appropriation Act for each year (MDA summary table), else BudgIT's approved-budget analysis for that year. CPI: the NBS rebased series (2024 = 100), else IMF WEO annual averages; never splice.
- [ ] **Step 4: Write `scripts/extract_budget_tables.py`:** reads a PDF's summary pages with pdfplumber; maps each published name to one consistent `ministry` name (a dict in the script; renames only, never merges); keeps the 15 sector ministries of design §6.2 (owner decision 2026-12-26; Finance and Budget excluded); writes the long-format CSV. It **stops with a report** (exit code 1) if a printed total differs from recurrent + capital by more than 1,000,000 naira, or rows differ from a printed subtotal by more than that. Conflicts go to the owner before continuing.
- [ ] **Step 5: Write `year_facts.csv` and `data/README.md`:** one provenance row per source (id, title, URL, table pages, date fetched); the CPI series used; the 2026 partial-year CPI note; every rename, merge and split.
- [ ] **Step 6: Run** the integration test and all five checks. Expected: pass.
- [ ] **Step 7: Write the checklist** `docs/learning-notes/stage-2-data-check.md`: at least 15 rows (≥ 5 per year, including each year's largest and smallest ministry and every renamed one), each with year, ministry, source id, page, and the three amounts, plus an empty `[ ]` box.
- [ ] **Step 8 (You): Verify.** Open each PDF page, compare the amounts, tick the box or note the difference. Claude fixes any differences, then re-runs Step 6.
- [ ] **Step 9: Commit** on `feat/budget-data`, merge: `data: add verified 2024-2026 federal budget by ministry`.

---

### Task 4 [You]: Ranking, change and real terms (`analysis/budget.py`, part 1)

**Files:** Create `src/policy_qa/analysis/budget.py` · Test `tests/unit/analysis/test_budget.py`

**Interfaces:**
- Consumes: DataFrames from `load_budget` / `load_year_facts` (Task 2); `QueryError`, `DataValidationError`.
- Produces:
  - `top_n(df: pd.DataFrame, year: int, n: int = 10, *, column: str = "total") -> pd.DataFrame`: that year's rows, sorted by `column` descending, first `n`, index reset.
  - `change_between(df: pd.DataFrame, from_year: int, to_year: int, *, column: str = "total") -> pd.DataFrame`: columns `ministry, from_value, to_value, change, pct_change` (percent), only ministries present in both years, sorted by `pct_change` descending then `ministry`.
  - `to_real_terms(df: pd.DataFrame, facts: pd.DataFrame, base_year: int = 2024) -> pd.DataFrame`: a copy with added float columns `recurrent_real`, `capital_real`, `total_real`.
  - Unknown year → `QueryError` whose message names the year and lists the available years; `n < 1` or `from_year == to_year` → `QueryError`; a df year missing from `facts`, or a missing `base_year` → `DataValidationError` match `"cpi"`.

- [ ] **Step 1 (Claude): Branch `feat/budget-analysis`; spec tests + stub** (`df`/`facts` fixtures load the Task 1 samples):

```python
def test_top_n(df):
    assert list(top_n(df, 2026, 2).ministry) == ["Education", "Health"]

def test_change_between_nominal(df):
    c = change_between(df, 2024, 2026)
    assert list(c.ministry) == ["Health", "Education"]        # +100% before +33%; Livestock excluded
    assert c.set_index("ministry").loc["Education", "change"] == 100_000_000_000
    assert c.set_index("ministry").loc["Education", "pct_change"] == pytest.approx(33.333, abs=0.01)

def test_real_terms(df, facts):
    r = to_real_terms(df, facts)
    edu_2026 = r[(r.year == 2026) & (r.ministry == "Education")]
    assert edu_2026.total_real.item() == pytest.approx(266_666_666_666.67, rel=1e-9)
    assert "total_real" not in df.columns                       # input not mutated

def test_real_change_shows_a_cut(df, facts):
    c = change_between(to_real_terms(df, facts), 2024, 2026, column="total_real").set_index("ministry")
    assert c.loc["Education", "pct_change"] == pytest.approx(-11.111, abs=0.01)

def test_unknown_year_is_a_query_error(df):                     # Review Focus 4
    with pytest.raises(QueryError, match=r"2023.*2024, 2025, 2026"):
        top_n(df, 2023)

# also: n=0 -> QueryError; change_between(df, 2025, 2025) -> QueryError;
# facts without 2025 -> DataValidationError match "cpi"
```

- [ ] **Step 2: Run** `uv run pytest tests/unit/analysis/test_budget.py -v`. Expected: FAIL. Claude commits `test(analysis): spec for ranking, change and real terms`.
- [ ] **Step 3 (You): Implement** the three functions (`pandas`: boolean filtering, `sort_values`, `head`, `merge` on `ministry`, `map` of years to CPI).
- [ ] **Step 4: Run** all five checks. Expected: pass.
- [ ] **Step 5: Commit** `feat(analysis): add top_n, change_between and to_real_terms` and merge.

---

### Task 5 [You]: Shares and capital vs recurrent, with your own tests (`analysis/budget.py`, part 2)

**Files:** Modify `src/policy_qa/analysis/budget.py`, `tests/unit/analysis/test_budget.py`

**Interfaces — Produces:**
- `share_of_total(df: pd.DataFrame, year: int, facts: pd.DataFrame) -> pd.DataFrame`: columns `ministry, total, share` (fraction of that year's `total_budget`), sorted by `share` descending.
- `capital_vs_recurrent(df: pd.DataFrame, year: int) -> pd.DataFrame`: columns `ministry, recurrent, capital, capital_share` (`capital / total`), sorted by `capital_share` descending.
- Unknown year → `QueryError` (same message style as Task 4).

- [ ] **Step 1 (Claude): Branch `feat/budget-shares`; stubs only.**
- [ ] **Step 2 (You, guided): Write the tests first**, using the known answers: 2026 shares Education 0.08, Health 0.06, Livestock 0.02 (in that order); 2026 capital shares Livestock 0.6, Health 0.5, Education 0.375 (in that order); an unknown year raises `QueryError`.
- [ ] **Step 3: Run** them. Expected: FAIL (`NotImplementedError`).
- [ ] **Step 4 (You): Implement** both functions.
- [ ] **Step 5: Run** all five checks. Expected: pass.
- [ ] **Step 6: Commit** `feat(analysis): add share_of_total and capital_vs_recurrent` and merge.

---

### Task 6 [You]: Charts (`analysis/plots.py`)

**Files:** Create `src/policy_qa/analysis/plots.py` · Test `tests/unit/analysis/test_plots.py`

**Interfaces:**
- Consumes: `top_n`, `to_real_terms` (Task 4).
- Produces:
  - `top_n_bar(df: pd.DataFrame, year: int, n: int = 10, *, real: bool = False) -> Figure`: horizontal bars of `total` (or `total_real`) in billions, largest at the top; x-axis from 0; x label `billion naira` or `billion naira, 2024 prices`; title contains the year. `real=True` on a df without `total_real` → `DataValidationError` match `"to_real_terms"`.
  - `ministry_trend(df: pd.DataFrame, ministry: str, *, real: bool = False) -> Figure`: one bar per year the ministry exists; unknown ministry → `QueryError` naming it.

- [ ] **Step 1 (Claude): Branch `feat/budget-plots`; spec tests + stub:**

```python
def test_top_n_bar(df):
    ax = top_n_bar(df, 2026, 2).axes[0]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["Health", "Education"]   # largest on top
    assert [p.get_width() for p in ax.patches] == [300, 400]                          # billions
    assert ax.get_xlim()[0] == 0 and "billion naira" in ax.get_xlabel() and "2026" in ax.get_title()

def test_top_n_bar_real(df, facts):
    ax = top_n_bar(to_real_terms(df, facts), 2026, 2, real=True).axes[0]
    assert "2024 prices" in ax.get_xlabel()

def test_ministry_trend_skips_missing_years(df):
    ax = ministry_trend(df, "Livestock").axes[0]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["2025", "2026"]

# also: real=True without total_real -> DataValidationError; ministry_trend(df, "Helth") -> QueryError match "Helth"
```

- [ ] **Step 2: Run** `uv run pytest tests/unit/analysis/test_plots.py -v`. Expected: FAIL. Claude commits `test(analysis): spec for budget charts`.
- [ ] **Step 3 (You): Implement** with `fig, ax = plt.subplots()`, `ax.barh` / `ax.bar`, and return `fig`.
- [ ] **Step 4: Run** all five checks. Expected: pass.
- [ ] **Step 5: Commit** `feat(analysis): add budget charts` and merge.

---

### Task 7 [Claude]: `policy-qa budget` commands

**Files:** Modify `src/policy_qa/pipeline.py`, `src/policy_qa/cli.py` · Test `tests/integration/test_budget_cli.py`

**Interfaces:**
- Consumes: Tasks 2, 4, 5; `get_settings().data_dir`.
- Produces: `pipeline.load_budget_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]` (reads `<data_dir>/curated/` files); CLI sub-app `budget` with `top --year INT --n INT [--real]` and `change --from INT --to INT [--real]`.
- Output: `top` prints `Top N ministries, YEAR (billion naira)` or `(billion naira, 2024 prices)`, then `  1. <ministry padded to 45> <amount to 1 decimal>`; `change` prints `Change FROM -> TO (billion naira[, 2024 prices])`, then one line per ministry: `<ministry> <from> -> <to> <+33.3%>`.

- [ ] **Step 1: Write the failing tests** (copy the Task 1 fixtures into `tmp_path/curated/` under the real file names, set `POLICY_QA_DATA_DIR`, clear the settings cache): `budget top --year 2026 --n 2` lists Education then Health with `400.0` and `300.0`; `budget change --from 2024 --to 2026 --real` contains `Education` and `-11.1%`; `budget top --year 2023` exits 1 with `Error:` and `2024, 2025, 2026`, no traceback; a missing curated file exits 1 with `Error:`; every output is ASCII (`result.output.isascii()`, Review Focus 5).
- [ ] **Step 2: Run** `uv run pytest tests/integration/test_budget_cli.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** the pipeline function and the Typer sub-app; catch `PolicyQAError` only.
- [ ] **Step 4: Run** all five checks, plus `uv run policy-qa budget top --year 2026 --n 10` on the real data. Expected: green, and a sensible top 10.
- [ ] **Step 5: Commit** on `feat/budget-cli`, merge: `feat(cli): add budget top and budget change`.

---

### Task 8 [You, Claude outlines]: The notebook

**Files:** Create `notebooks/stage-2-budget-explorer.ipynb`

- [ ] **Step 1 (Claude):** create the notebook with markdown headings only: 1 The data and where it comes from · 2 Where the money goes in 2026 · 3 Who gained and lost, 2024→2026 (nominal) · 4 The same in 2024 prices · 5 Capital vs recurrent · 6 Proposed vs approved (58.18 vs 68.32 trillion naira in 2026) · 7 Conclusion.
- [ ] **Step 2 (You):** fill each section with a few cells that **call `policy_qa` functions** (no calculations written in the notebook) and one or two sentences of your own interpretation.
- [ ] **Step 3: Run** "Restart Kernel and Run All" in Jupyter (`uv run jupyter lab`). Expected: no errors, all charts visible.
- [ ] **Step 4: Commit** with outputs on `feat/notebook`, merge: `docs: add Stage 2 budget notebook`. Check that GitHub renders it.

---

### Task 9 [You, Claude assists]: Stage 2 wrap-up

- [ ] **Step 1 (Claude):** "Stage 2 demo" section in `README.md` (both commands with real output, one chart image exported from the notebook, link to the notebook); update the stage table.
- [ ] **Step 2 (You):** `docs/learning-notes/stage-2.md` in your own words.
- [ ] **Step 3:** all five checks green on `main`; CI badge green; `git tag stage-2` and push the tag.
