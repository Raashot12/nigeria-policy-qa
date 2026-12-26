# Stage 2 — Budget Explorer (pandas) — Design

**Date:** 2026-12-25 · **Status:** Draft for approval · **Parent design:** [architecture design](2026-12-01-architecture-design.md) §8 "Stage 2"

---

## 1. Intent — what and why

Stage 1 made the project read budget **speeches**. Stage 2 makes it analyse budget **numbers**: how the
Nigerian federal budget is shared between ministries, how that changed from 2024 to 2026, and whether
the changes are real growth or just inflation.

Why (from the parent design and the owner's decisions):

1. **Learning.** The owner learns pandas (DataFrames, CSV loading, validation, filtering, grouping,
   joining, percentage change), basic charts with matplotlib, and Jupyter notebooks, each one solving a
   real problem in this build.
2. **Portfolio.** The blueprint's milestone is "a clean Jupyter Notebook pushed to GitHub analysing a
   real dataset". The notebook must render on GitHub with its charts and tell an honest story.
3. **Usefulness.** Citizens, journalists and civil society can see where the money goes, as approved by
   the National Assembly, and how much it is really worth after inflation.

## 2. Decisions taken by the owner (2026-12-25)

| Decision | Choice |
|---|---|
| Dataset | **Recent federal budgets by ministry, 2024–2026** (not the old 2018–2020 CSVs, not World Bank indicators) |
| Inflation | **Include an inflation adjustment** (real terms, in 2024 naira) alongside nominal figures |
| Getting the data | **Approach A: Claude extracts, the owner verifies.** Claude writes a one-off extraction script that turns the source PDF tables into a draft CSV; the owner checks a sample of rows against the PDFs with a checklist and fixes anything wrong |

## 3. Goals, non-goals, anti-goals

**Goals**
- A small, verified, committed dataset: about 20 of the largest federal ministries × 3 years.
- A loader that rejects malformed data with a clear message, like `TextLoader` does for files.
- Analysis functions that answer: top N ministries in a year, change between years (nominal and real),
  each ministry's share, capital vs recurrent.
- Chart functions reusable by the notebook, the CLI and the Stage 4 app.
- A notebook on GitHub that tells the story with those functions, with outputs committed.
- `policy-qa budget …` CLI commands.

**Non-goals**
- Wiring the tables into the Q&A pipeline (parent design §6.5; possible v2).
- State or local government budgets.
- Line-item or project-level detail (ministry totals only).
- Actual spending or releases (only **approved** allocations; the speech shows releases lag far behind,
  which the notebook may mention as context, not analyse).
- Forecasting, interactive dashboards (Stage 4).

**Anti-goals** (failure even if it "works")
- A number in the dataset that cannot be traced to a named source document and page.
- Presenting nominal growth as if it were real growth; any chart without units and the year basis.
- Misleading charts (truncated bar axes, unlabelled units, mixing proposed and approved figures).
- A notebook that only runs on the author's machine, or that holds logic instead of calling `policy_qa`
  functions (parent anti-goal: "notebooks as the source of truth for logic").
- Code the owner cannot explain line by line.

## 4. Constraints

- Python 3.12, `uv`, the existing quality gates: `pytest` (coverage ≥ 85%), `ruff`, `mypy`, `lint-imports`.
- Layer rule (parent §6.1): `ingest/` and `analysis/` sit in the same layer and must not import the CLI or
  pipeline; both may import `core/`.
- The owner is a learner: each owner task must be small, with spec tests, and explained step by step.
- No official machine-readable federal MDA dataset was found (recon 2026-12-25); the figures live in PDF
  tables (Appropriation Acts; BudgIT analyses of the 2024, 2025 and 2026 approved budgets).

## 5. Approaches considered (for getting the data)

| Approach | Trade-off | Outcome |
|---|---|---|
| **A. Claude extracts, owner verifies** | Fast and accurate; the owner learns data verification; time stays on pandas | **Chosen by the owner** |
| B. Owner types ~60 rows by hand | Simple, but slow, typo-prone, teaches little Python | Rejected |
| C. Owner writes a `pdfplumber` extractor | Teaches PDF tables, but fiddly, slow, pulls focus from pandas; Stage 3 covers PDF reading | Rejected |

## 6. The data

### 6.1 Sources (rule)
- **Prefer the official Appropriation Act** for each year (Budget Office of the Federation / National
  Assembly), using its MDA summary table. **Fall back to BudgIT's approved-budget analysis** for a year
  only if the official table can't be obtained or extracted; record which was used.
- All three years must be **approved** figures (never the proposal in the budget speech). Note for the
  notebook: the 2026 speech proposed 58.18 trillion naira total expenditure, while BudgIT reports the
  approved 2026 budget at 68.32 trillion naira, a useful "proposed vs approved" illustration.
- Every source is recorded in `data/README.md`: URL, document title, page(s) of the table, date fetched.

### 6.2 `data/curated/fg_budget_by_ministry_2024_2026.csv` (committed)
One row per ministry per year ("long" format). Columns:

| Column | Type | Meaning |
|---|---|---|
| `year` | int | 2024, 2025 or 2026 |
| `ministry` | str | One consistent name used across years (e.g. "Federal Ministry of Health and Social Welfare") |
| `ministry_as_published` | str | The name exactly as printed in that year's source |
| `recurrent` | int | Recurrent allocation (personnel + overhead), in **naira** (whole naira, not millions) |
| `capital` | int | Capital allocation, in naira |
| `total` | int | `recurrent + capital`, in naira |
| `source` | str | Short id of the source document, matching a row in `data/README.md` (e.g. `appropriation-2025`) |

Rules:
- **What a row is:** one top-level head in the source's **summary by MDA** table, i.e. a ministry *with
  its agencies* (Health includes its teaching hospitals and agencies), exactly as the summary prints it.
  Top-level heads that aren't called "Ministry" but are executive spending heads (Presidency, Office of the
  SGF, Police, Defence, etc.) **are** rows, kept as the summary groups them. In the data and the notebook,
  `ministry` therefore means "ministry or equivalent spending head (MDA group)".
- **Not rows:** Service-Wide Votes, statutory transfers, debt service, and any other line that isn't an
  MDA head.
- **Which rows (owner decision, 2026-12-26):** 15 **sector ministries**, the same for every year:
  Education, Health, Defence, Police, Interior, Works, Agriculture, Power, Water Resources, Housing,
  Transport, Humanitarian Affairs, Youth, Justice, Environment. **Finance and Budget are excluded**:
  their printed heads mostly hold government-wide money (Finance includes the Debt Management Office's
  debt service, about 15.8 trillion naira in 2026; Budget includes the Service Wide Vote, whose printed
  2025 figures exceed the Budget head's own total). The notebook and chart titles say "15 sector
  ministries", never "all ministries".
- **Renamed, merged or split ministries:** a pure **rename** (same body, new name) shares one `ministry`
  value across years. A **merge or split** is *not* combined: each source line stays its own row under its
  own name, so a body that did not exist in a year has **no row** for that year (never a zero, never a
  sum of predecessors). Every rename, merge and split is listed in `data/README.md` and noted in the
  notebook wherever it affects a comparison. This keeps "one row = one printed line on one page".
- **Which "approved" figure:** the **original Appropriation Act** for each year, without supplementary
  appropriations or amendments, so the three years are like for like (2026 has no supplementary yet).
  Any 2024 supplementary is mentioned in `data/README.md`, not added in.
- **Printed figures win, and conflicts stop the work:** the CSV stores `recurrent` and `capital` as printed;
  `total` is their sum. If a printed total differs from recurrent + capital by more than 1 million naira, or
  the rows don't add up to a printed subtotal by more than that, the extraction script stops and reports
  it. Claude brings it to the owner, and the decision is recorded in `data/README.md`. Nothing is adjusted
  silently.
- If a source gives only totals for some ministry (no capital/recurrent split), that is a **question for the
  owner** before proceeding, not something to fill in silently.

### 6.3 `data/curated/year_facts.csv` (committed)
One row per year: `year`, `cpi_avg` (annual average of the National Bureau of Statistics consumer price
index, one consistent series), `total_budget` (approved aggregate expenditure, naira), `source`.
- `total_budget` lets the notebook show each ministry's share of the **whole** budget, not just of the
  20 ministries.
- **CPI series, in this order of preference:** (1) the NBS rebased CPI (base 2024 = 100, introduced in
  January 2025), so the 2024 average is 100 by construction, with 2025 and 2026 averages from the same
  series; (2) if NBS monthly values on that base can't be obtained for all three years, the IMF World
  Economic Outlook annual-average CPI for Nigeria (one consistent series). **Never splice** two bases
  together. The series used is named in `data/README.md` and the notebook.
- For 2026, the year is not complete: use the average of the months published so far, and say so in
  `data/README.md` and the notebook.

### 6.4 Extraction (Claude) and verification (owner)
- `scripts/extract_budget_tables.py` (not part of the `policy_qa` package; not covered by coverage) turns
  each source PDF's table into rows, using `pdfplumber` as a **dev-only** dependency.
- **Automatic checks in the script:** per year, the sum of the extracted rows for the ministries in the
  source table matches the table's own subtotal where one is printed; `total == recurrent + capital`.
- **Owner verification checklist** (`docs/learning-notes/stage-2-data-check.md`): at least 5 rows per year
  (15 total) checked by hand against the PDF page, including the largest and smallest ministry each year,
  plus every renamed or merged ministry. Each checked row is ticked with the page number.

## 7. Architecture (what goes where)

| Module | Owner / Claude | Job |
|---|---|---|
| `core/exceptions.py` | Claude | Add `DataValidationError(PolicyQAError)` |
| `ingest/tabular.py` | **Owner** | `load_budget(path) -> DataFrame` and `load_year_facts(path) -> DataFrame`: read with explicit dtypes, then validate: required columns present, types correct, no negative amounts, `total == recurrent + capital`, no duplicate (`year`, `ministry`) rows. Any failure raises `DataValidationError` with a message naming the column/row |
| `analysis/budget.py` | **Owner** | `top_n(df, year, n)`, `change_between(df, from_year, to_year)` (absolute and % change per ministry present in both years), `share_of_total(df, year, facts)`, `capital_vs_recurrent(df, year)`, `to_real_terms(df, facts, base_year=2024)` (adds `*_real` columns: `amount × cpi_base / cpi_year`) |
| `analysis/plots.py` | **Owner** | `top_n_bar(df, year, n, real=False) -> Figure` (horizontal bars, labelled in billions of naira, axis from zero), `ministry_trend(df, ministry, real=False) -> Figure`. Functions **return** a matplotlib `Figure`, never call `plt.show()` |
| `notebooks/stage-2-budget-explorer.ipynb` | **Owner** (Claude gives an outline) | The story: where the money goes in 2026; who gained and lost 2024→2026, nominal vs real; capital vs recurrent; proposed vs approved. Imports every calculation from `policy_qa`; committed with outputs |
| `pipeline.py` | Claude | Thin functions the CLI calls (e.g. `budget_top(year, n, real)`), reading the curated CSVs |
| `cli.py` | Claude | `policy-qa budget top --year 2026 --n 10 [--real]` and `policy-qa budget change --from 2024 --to 2026 [--real]`; data errors print `Error: …`, exit 1 |
| `scripts/extract_budget_tables.py`, curated CSVs, `data/README.md` rows | Claude (owner verifies) | §6 |
| Test fixtures `tests/fixtures/budget_sample.csv`, `year_facts_sample.csv` | Claude | 3 ministries × 3 years with hand-computable answers, including one ministry missing a year |

**Dependencies (Claude):** `pandas` and `matplotlib` (runtime); `pandas-stubs`, `jupyter`/`ipykernel`,
`pdfplumber` (dev). Tests use matplotlib's non-interactive `Agg` backend.

## 8. Testing and verification

- **Spec tests first**, as in Stage 1: Claude writes failing tests for `tabular.py`, `plots.py` and most of
  `budget.py`; the owner implements until they pass.
- **The owner writes some tests** (parent design: a growing share from Stage 2): the owner writes the tests
  for `share_of_total` and `capital_vs_recurrent`, with guidance, before implementing them.
- Plots are tested by inspecting the returned `Figure` (number of bars, labels, axis starting at zero),
  not by comparing images.
- Integration test: the real curated CSVs load and validate (they are committed, so CI can do this).
- The notebook is run by the owner before committing; it is **not** executed in CI (my call: keeps CI fast).
- All five checks stay green; coverage stays ≥ 85%.

## 9. Success — what "done" looks like

- The curated CSVs are committed, every row traceable to a source page, the verification checklist ticked.
- `uv run policy-qa budget top --year 2026 --n 10` and `… budget change --from 2024 --to 2026 --real` work.
- The notebook renders on GitHub showing at least: a top-10 bar chart for 2026; a table of 2024→2026 change
  per ministry, nominal and real; one chart contrasting nominal and real growth; capital vs recurrent; a
  short written conclusion in the owner's words.
- README gets a "Stage 2 demo" section; `docs/learning-notes/stage-2.md`; tag `stage-2`.

## 10. Decided vs left to the builder

**Decided:** everything in §2, §6.2–6.4 column sets and rules, the owner/Claude split in §7, matplotlib,
long format, approved figures only, base year 2024, notebook committed with outputs and not run in CI.

**Calls made by Claude (owner may override):** committing the curated data; `year_facts.csv` with
`total_budget`; ~20 ministries chosen by 2026 size; a row = an MDA head with its agencies, as the summary
table prints it; renames share a name but merges/splits are not combined; original Appropriation Acts only
(no supplementaries); printed figures win and conflicts stop the work; CPI = NBS rebased series, else IMF
WEO, never spliced; the `budget change` command in addition to `budget top`; the owner writing tests for two
functions; checklist size (≥ 15 rows).

**Left to the builder:** exact function signatures beyond those named; internal helper functions; which
source PDF pages to use within the rule in §6.1; chart styling within the anti-goals; task order in the plan.
