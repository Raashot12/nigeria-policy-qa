# Policy & Budget Q&A Assistant

[![CI](https://github.com/Raashot12/nigeria-policy-qa/actions/workflows/ci.yml/badge.svg)](https://github.com/Raashot12/nigeria-policy-qa/actions/workflows/ci.yml)

Ask questions about Nigerian policy documents and budgets, and get answers **with sources**.
It's a learn-by-building machine learning project built in four stages: text processing,
then pandas budget analysis, then semantic search with retrieval-augmented generation (RAG),
then a deployed web app.

| Stage | What it adds | Status |
|---|---|---|
| 1 | Load, clean and split speeches; word statistics; explainable keyword search | ✅ Done |
| 2 | Federal budget by ministry, 2024-2026, with pandas: rankings, changes, inflation, charts | ✅ Done |
| 3 | Semantic search and RAG answers with citations (plus a LangChain comparison) | Next |
| 4 | Streamlit web app on Hugging Face Spaces | Planned |

## Quickstart

```powershell
uv sync
uv run policy-qa --help
```

## Stage 1 demo

Every result shows **how well** it matched (`score`), **why** (`matched: …`) and **exactly
where** it came from (`chunk_id`, the document and its sentence number). Nothing is a black box.

### Try it straight after cloning

The repository includes a short sample speech:

```powershell
uv run policy-qa search tests/fixtures/budget_speech_sample.txt inflation subsidy
```

```text
#1 [budget_speech_sample:s4] score=0.50 (matched: inflation)
    Inflation remains our biggest challenge.

#2 [budget_speech_sample:s5] score=0.50 (matched: subsidy)
    We will reduce the fuel subsidy gradually.

#3 [budget_speech_sample:s6] score=0.50 (matched: inflation)
    Education and inflation are linked: when prices rise, school fees rise.
```

### On the real 2026 Budget Speech

The President's 2026 Budget Speech (19 December 2025) is not committed. See
[data/README.md](data/README.md) for its source. Save it as a PDF, then extract the text:

```powershell
pdftotext -enc UTF-8 budget_speech_2026.pdf data/raw/budget_speech_2026.txt
```

**What is the speech about?** Word counts with filler words ("the", "and", …) removed:

```powershell
uv run policy-qa stats data/raw/budget_speech_2026.txt --top 10
```

```text
Total words: 2125
Unique words: 890

  1. budget               29
  2. 2026                 16
  3. naira                15
  4. national             15
  5. trillion             14
  6. security             11
  7. nigeria              10
  8. not                  10
  9. 2025                 9
 10. capital              9
```

**Where does it talk about education and health?**

```powershell
uv run policy-qa search data/raw/budget_speech_2026.txt education health --k 3
```

```text
#1 [budget_speech_2026:s58] score=1.00 (matched: education, health)
    1) Defence and security: 5.41 trillion naira 2) Infrastructure: 3.56 trillion naira 3) Education: 3.52 trillion naira 4) Health: 2.48 trillion naira

#2 [budget_speech_2026:s77] score=1.00 (matched: education, health)
    B. Human Capital Development: Education and Health

#3 [budget_speech_2026:s80] score=0.50 (matched: education)
    31. In education, we are expanding access to higher education through the Nigerian Education Loan Fund.
```

### What real documents taught Stage 1

Running the tool on the real speech exposed problems the sample didn't have. Each one was
fixed test-first:

- **PDF page furniture.** A "Source: …" footer and a "Page N of 6" line on every page added
  192 words of noise (8% of the text). Lines repeated 3 or more times are now treated as
  headers or footers and removed.
- **Sentences broken across pages** ("…barring" / "major supply shocks.") are rejoined at the
  page break.
- **Numbered paragraphs and lists** (`22.`, `1)`, `B.`) each start their own chunk, instead of
  sticking to the previous sentence (52 of 175 chunks were affected).
- **Nigerian titles** such as `Rt.`, `Sen.` and `Govt.` no longer end a sentence.

### Known limitation (by design)

Keyword search matches whole words exactly, ignoring case and punctuation:

```powershell
uv run policy-qa search data/raw/budget_speech_2026.txt subsidies
```

```text
No matches for: subsidies
```

It can't tell that "subsidies" and "subsidy", or "school fees" and "education costs", are
related. Stage 3 replaces it with semantic search through the same `Retriever` interface,
without changing the pipeline or the CLI.

## Stage 2 demo

**Where does Nigeria's federal budget go, and how much is it really worth once inflation is
removed?** Stage 2 answers that for the 15 sector ministries in the approved 2024, 2025 and 2026
budgets, taken from the official Appropriation Acts and checked row by row
([sources and decisions](data/README.md)). The curated data is committed, so these commands
work straight after cloning.

**The biggest ministry budgets in 2026:**

```powershell
uv run policy-qa budget top --year 2026 --n 5
```

```text
Top 5 ministries, 2026 (billion naira)
  1. Works                                            3,590.6
  2. Agriculture                                      3,574.7
  3. Defence                                          3,158.2
  4. Education                                        2,558.6
  5. Health                                           2,506.2
```

**What changed from 2024 to 2026, in 2024 prices** (`--real` removes inflation using the CPI):

```powershell
uv run policy-qa budget change --from 2024 --to 2026 --real
```

```text
Change 2024 -> 2026 (billion naira, 2024 prices)
Transport                                          110.1 ->      326.9   +197.1%
Agriculture                                        996.9 ->    2,554.2   +156.2%
Works                                            1,026.7 ->    2,565.6   +149.9%
...
Education                                        1,589.4 ->    1,828.2    +15.0%
Environment                                        110.9 ->      125.4    +13.1%
Interior                                           471.7 ->      517.1     +9.6%
Police                                             969.7 ->      953.8     -1.6%
Housing                                            168.8 ->      103.8    -38.5%
```

### A raise on paper, a cut in reality

Police got 37.7% more naira in 2026 than in 2024. But prices rose by about 40% over the same
two years, so in 2024 prices its budget actually **fell by 1.6%**.

| On paper | In 2024 prices |
|---|---|
| ![Police budget by year, in naira as published: it rises every year](docs/images/police-nominal.png) | ![Police budget by year, in 2024 prices: 2026 is below 2024](docs/images/police-real.png) |

**The full story is in the notebook:**
[notebooks/stage-2-budget-explorer.ipynb](notebooks/stage-2-budget-explorer.ipynb). It covers
where the money goes, who gained and lost, capital vs recurrent spending, and how the approved
2026 budget (68.32 trillion naira) compares with the 58.18 trillion naira proposed in the
budget speech. Every number in it comes from a tested `policy_qa` function.

### What real data taught Stage 2

- **The official tables don't always agree with themselves.** In the 2026 Act, three
  ministries (Police, Education, Health) print figures that contradict each other: a misprinted
  agency line, a ministry line that disagrees with the total line, agencies that add up to
  1 billion naira less. Each conflict was found by an automatic check, then decided by hand and
  recorded with page numbers.
- **One year was a scan.** The 2024 Act has no text layer, so its rows were transcribed by eye
  and every one was checked against the page.
- **Money values must stay exact.** Amounts are stored as whole naira (`int64`). Copying a
  printed total that was off by 1 naira broke the loader's `total = recurrent + capital`
  check, so totals are now computed, never copied.

## How it works

```text
Stage 1:  .txt file ─► TextLoader ─► clean_text ─► split_sentences ─► KeywordRetriever ─► ranked hits
                      (encodings)   (page noise)   (Chunks + offsets)  (score + explanation)

Stage 2:  curated CSVs ─► load_budget / load_year_facts ─► to_real_terms ─► top_n / change_between ─► tables, charts
                          (validated: exact sums, no gaps)   (CPI, 2024 prices)  share_of_total / capital_vs_recurrent
```

| Module | Job |
|---|---|
| `ingest/text_loader.py` | Read UTF-8, UTF-16 or cp1252 files; clear errors for missing, empty or unreadable files |
| `text/cleaning.py` | Fix line endings, hyphen breaks, page numbers, headers and footers, and spacing |
| `text/sentences.py` | Split into sentence `Chunk`s whose offsets point back into the text |
| `text/stats.py` | Tokenise, count words, find the most frequent meaningful words |
| `retrieval/keyword.py` | Rank sentences by the share of query words they contain, and say why |
| `ingest/tabular.py` | Load the budget CSVs and reject bad data: missing columns, non-numbers, totals that don't add up, duplicates |
| `analysis/budget.py` | Rankings, changes between years, real terms, shares of the budget, capital vs recurrent |
| `analysis/plots.py` | Bar charts that start at zero and label their units |
| `pipeline.py` | The only place that knows the order of the steps |
| `cli.py` | A thin layer: parse arguments, call the pipeline, print the results |

Layers are enforced by `import-linter`. Higher layers (the CLI, the pipeline) may import
lower ones (text, retrieval, core), never the other way round.

## Checks (the same ones CI runs)

```powershell
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run lint-imports
```

182 tests, 100% line coverage, on Ubuntu and Windows.

## Documentation

- [Architecture design](docs/design/2026-12-01-architecture-design.md)
- [Plan: foundation + Stage 1](docs/plans/2026-12-01-foundation-and-stage-1.md)
- [Stage 2 design](docs/design/2026-12-25-stage-2-budget-explorer-design.md) and [plan](docs/plans/2026-12-25-stage-2-budget-explorer.md)
- [Stage 2 notebook](notebooks/stage-2-budget-explorer.ipynb)
- Learning notes: [Stage 1](docs/learning-notes/stage-1.md), [Stage 2](docs/learning-notes/stage-2.md)
- [Decision records](docs/decisions/)
- [Data sources](data/README.md)
