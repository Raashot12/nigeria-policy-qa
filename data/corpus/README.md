# The Stage 3 document library

These are the documents `policy-qa index` reads and `policy-qa find` searches. The list, with each
document's official URL, checksum and page count, is [`sources.csv`](sources.csv). The files
themselves are **not** in git: run `uv run python scripts/fetch_corpus.py` to download them into
`data/raw/corpus/` and check that they match.

Rules (design §6.1): official federal government sources only, text PDFs or official web pages, no
news copies or other secondary versions. A document that couldn't be found is listed under "Gaps",
never replaced.

## The documents

| `doc_id` | What it is | Why it's here |
|---|---|---|
| `budget_speech_2024` | The President's 2024 budget presentation to the National Assembly ("Budget of Renewed Hope"), 29 Nov 2023. Text PDF, 8 pages, numbered paragraphs | The 2024 speech: what the government said it would do and why |
| `budget_signing_remarks_2025` | The President's remarks at the signing of the 2025 budget ("Budget of Restoration"), 28 Feb 2025. State House web page, about 540 words | The only official text found about the 2025 budget from the President (the presentation speech itself wasn't found: see Gaps) |
| `budget_speech_2026` | The President's 2026 budget presentation, 19 Dec 2025. State House web page, about 2,100 words | The 2026 speech |
| `mtef_fsp_2025_2027` | 2025–2027 Medium Term Expenditure Framework and Fiscal Strategy Paper. Text PDF, 70 pages | The explainer behind the 2025 budget: assumptions (oil price, exchange rate), revenue, deficit, fiscal strategy |
| `mtef_fsp_2026_2028` | 2026–2028 MTEF and FSP. Text PDF, 74 pages | The same for 2026. Much of its wording repeats the 2025–2027 paper, which makes it a fair test: search has to find the right year, not just the right topic |
| `budget_call_circular_2025` | FGN 2025 Budget Call Circular, the Budget Office's instructions to ministries for preparing the 2025 budget. Text PDF, 48 pages | How the budget is prepared: ceilings, timelines, priorities |

All six were found on 2026-12-29 on [budgetoffice.gov.ng](https://budgetoffice.gov.ng/) and
[statehouse.gov.ng](https://statehouse.gov.ng/). Web pages count as one page each, and their
search results show "web page" instead of a page number.

## Gaps (looked for, not found or not usable)

- **2025 budget presentation speech** (December 2024): not on the Budget Office or State House sites.
  The 2025 signing remarks are used instead, as a different official document, not as a substitute
  copy.
- **Federal Citizens' Guide to the Budget, 2024–2026:** the Budget Office lists editions up to 2023 only.
- **2026 Budget Call Circular:** the "2026 Abridged FGN Call Circular" download asks for a login.
- **2025 Appropriation Act Implementation Guideline:** a scanned document (text on 2 of 14 pages),
  refused under the text-only rule.
- **"Budget at a glance" or an Explanatory Memorandum with prose, 2024–2026:** not found.

## If a checksum fails

`fetch_corpus.py` reports `FAIL` for a file that differs from the one recorded (and carries on with
the others), and `policy-qa index` refuses to read such a file. A search on an index built from an
older copy says the index is out of date. For a PDF, a different checksum means a different
document. A web page, though, can change around the speech (for example the site's "latest news"
list), so a fresh download of `budget_signing_remarks_2025` or `budget_speech_2026` may fail the
check even though the speech is the same. Open the page, confirm the speech text is unchanged, then
blank that row's `sha256` and `pages` and run `fetch_corpus.py --record` again. Rebuild the index
afterwards (`policy-qa index`).
