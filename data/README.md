# Data sources

Every dataset the project uses is recorded here. Raw files live in `data/raw/` and are not
committed. This table is how anyone can fetch them again. Curated files in `data/curated/` are
committed: they are small, made of public figures, and every number traces back to a row below.

## Stage 1: budget speech

| Dataset | Source URL | Date fetched | Licence / terms | Used in stage |
|---|---|---|---|---|
| `raw/budget_speech_2026.txt`: President Tinubu's 2026 Budget Speech (19 Dec 2025), text extracted with `pdftotext -enc UTF-8` from a 6-page PDF of the speech | https://www.vanguardngr.com/2025/12/2026-budget-president-tinubus-full-speech/ (the PDF notes it is *not* the official Budget Office PDF) | 2026-12-21 | News publication (© Vanguard). Used for personal study only; not redistributed, so the file stays out of git | 1 |

## Stage 2: federal budget by ministry, 2024–2026

### Curated files

- `curated/fg_budget_by_ministry_2024_2026.csv`: 15 sector ministries × 3 years. Built by
  `scripts/extract_budget_tables.py` from the sources below. Amounts are whole naira; `recurrent` is
  personnel + overhead as printed, `capital` as printed, `total` = recurrent + capital.
- `curated/year_facts.csv`: one row per year: the price index (`cpi_avg`) and the whole approved
  budget (`total_budget`).

### Sources

| `source` id | Document | Where the figures are | URL | Fetched |
|---|---|---|---|---|
| `appropriation-2024` | 2024 Appropriation Act, signed copy (scanned image, 2,050 pages) | First summary line of each ministry's section; PDF pages listed in `scripts/transcribed_2024.csv` (typed by eye, every row checked by the owner) | https://budgetoffice.gov.ng/index.php/2024-appropriation-act/2024-appropriation-act/download | 2026-12-25 |
| `appropriation-2025` | 2025 Appropriation Act as passed (text PDF, 2,185 pages) | Each ministry's summary table; first PDF page per ministry in `START_PAGES` in the script | https://budgetoffice.gov.ng/index.php/2025-appropriation-act-as-passed/2025-appropriation-act-as-passed/download | 2026-12-25 |
| `appropriation-2026` | 2026 Appropriation Act details (text PDF, 2,635 pages) | Each ministry's summary table; first PDF page per ministry in `START_PAGES` in the script (= table-of-contents page + 31) | https://budgetoffice.gov.ng/index.php/2026-appropriation-act-details/2026-appropriation-act-details-pdf/download | 2026-12-25 |
| `year-facts-2024` | `total_budget`: 2024 Act, Explanatory Memorandum (PDF page 3): ₦28,777,404,073,861. `cpi_avg`: NBS CPI, rebased so that the **2024 average = 100** | as stated | 2024 Act URL above; NBS CPI December 2025 release (rebasing note) | 2026-12-26 |
| `year-facts-2025` | `total_budget`: **₦54.99 trillion as published, rounded to the nearest ₦10 bn** (54,990,000,000,000): neither online copy of the 2025 Act (as passed; signed scan) contains its Explanatory Memorandum, and the exact figure was not found. The same total appears in BudgIT's 2025 approved-budget analysis and in reports of the Senate passage and the signing (28 Feb 2025); its parts (statutory 3.65 + recurrent 13.06 + capital 23.96 + debt service 14.32 trillion) add up to it. Only used for each ministry's share of the whole budget (error under 0.02%). `cpi_avg`: 123.01 = 100 × (1 + 23.01%), the NBS twelve-month average headline inflation to December 2025 over the 2024 average | as stated | https://budgit.org/wp-content/uploads/2025/05/2025FGBudgetAnalysisFinal.pdf; NBS CPI December 2025 release (released 15 Jan 2026) | 2026-12-26 |
| `year-facts-2026` | `total_budget`: 2026 Act, Explanatory Memorandum (PDF page 4): ₦68,323,309,818,667. `cpi_avg`: 140.75, the average of the **eleven months of 2026 published so far, January to November** (2026 is not finished; design §6.3). Derived from NBS figures: the twelve-month average change to November 2026 of 15.12% on the 2025 average 123.01 gives 139.95 for December 2025 to November 2026; taking out the December 2025 index (131.2) leaves (12 × 139.95 − 131.2) / 11 = 140.75 | as stated | 2026 Act URL above; NBS CPI November 2026 release (released 15 Dec 2026) | 2026-12-26 |

**CPI caveat.** nigerianstat.gov.ng did not respond when this was built, so the NBS figures above were
taken from several news reports of the NBS releases, which agree with each other (for example
ThisDay, BusinessDay and Leadership). Check them against the NBS PDFs when the site is reachable.
Never mix this series with the old (2009 = 100) one.

### Rules and decisions behind the data

- **Approved, original Acts only.** All three Acts were later repealed and re-enacted (for example
  the 2026 Act was re-enacted in December 2026 at ₦66.45 trillion, down from ₦68.32 trillion).
  Supplementary and re-enacted versions are **not** used, so the three years compare like for like.
- **The 15 sector ministries** (owner decision, 2026-12-26): Agriculture, Defence, Education,
  Environment, Health, Housing, Humanitarian Affairs, Interior, Justice, Police, Power, Transport,
  Water Resources, Works, Youth. Each row is the ministry **with its agencies**, as its summary table
  prints it. **Finance and Budget are excluded**: Finance's line includes the Debt Management
  Office's debt service (₦15.81 trillion in 2026), and Budget's line includes the Service Wide Vote.
- **Renames** (same ministry, one `ministry` value): Agriculture was "Federal Ministry of Agriculture
  and Rural Development" in the 2024 Act and "... and Food Security" from 2025. Smaller wording
  differences ("- HQTRS", "HEADQUARTERS") are kept in `ministry_as_published`.
- **Merges and splits:** none affect these 15 ministries in 2024–2026.
- **Owner rulings on errors inside the 2026 Act** (2026-12-26):
  - *Police* (PDF page 358): one agency line is misprinted by ₦4 bn, so the printed total line
    (₦1,330.9 bn) doesn't add up. Used: the ministry line, ₦1,334,911,895,117, which does.
  - *Education* (pages 1848 and 1853): the top ministry line (₦2,398.8 bn) disagrees with the bottom
    total line (₦2,558.6 bn). Used: the bottom total line, which the 268 agency lines add up to.
  - *Health* (pages 2269 and 2273): the ministry and total lines agree (₦2,506,157,133,351), but the
    agency lines add up to ₦1 bn less. Used: the printed ministry line.
- **Rounding:** where a printed total differs from personnel + overhead + capital by a few naira,
  the dataset's `total` is the sum of the parts.

`data/eval/golden_qa.jsonl` (Stage 3) is hand-written and committed.

## Search index

`index/` holds the search index of the library in `corpus/sources.csv`: the passages (`chunks.jsonl`),
their vectors (`vectors.npy`, `ids.json`) and what it was built from (`manifest.json`). It is committed,
about 3 MB, because the web app loads it instead of the documents. After changing the library or a passage
setting, run `uv run policy-qa index` and commit the result; a test fails until you do.
