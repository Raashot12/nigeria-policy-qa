# Data sources

Every dataset the project uses is recorded here. Raw files live in `data/raw/` and are not
committed. This table is how anyone can fetch them again.

| Dataset | Source URL | Date fetched | Licence / terms | Used in stage |
|---|---|---|---|---|
| `raw/budget_speech_2026.txt`: President Tinubu's 2026 Budget Speech (19 Dec 2025), text extracted with `pdftotext -enc UTF-8` from a 6-page PDF of the speech | https://www.vanguardngr.com/2025/12/2026-budget-president-tinubus-full-speech/ (the PDF notes it is *not* the official Budget Office PDF) | 2026-12-21 | News publication (© Vanguard). Used for personal study only; not redistributed, so the file stays out of git | 1 |

`data/eval/golden_qa.jsonl` (Stage 3) is hand-written and committed.
