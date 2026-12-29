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
| 3 | Semantic search over official budget documents, measured against keyword search (part 1); answers with citations (part 2); a LangChain comparison (3b) | Part 1 ✅ Done, part 2 next |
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
Transport                                          110.1 ->      325.1   +195.4%
Agriculture                                        996.9 ->    2,539.7   +154.8%
Works                                            1,026.7 ->    2,551.1   +148.5%
...
Education                                        1,589.4 ->    1,817.8    +14.4%
Environment                                        110.9 ->      124.7    +12.5%
Interior                                           471.7 ->      514.1     +9.0%
Police                                             969.7 ->      948.4     -2.2%
Housing                                            168.8 ->      103.2    -38.8%
```

### A raise on paper, a cut in reality

Police got 37.7% more naira in 2026 than in 2024. But prices rose by about 40% over the same
two years, so in 2024 prices its budget actually **fell by 2.2%**.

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

## Stage 3 part 1 demo

**Search official budget documents by meaning, not just by matching words, and measure whether
that is actually better.** The library is six official documents (202 pages): the 2024 and 2026
budget speeches, the President's remarks at the 2025 budget signing, the 2025-2027 and
2026-2028 Medium-Term Expenditure Frameworks, and the 2025 Budget Call Circular
([list, sources and gaps](data/corpus/README.md)). The documents aren't in git; one command
downloads and checks them.

```powershell
uv run python scripts/fetch_corpus.py   # download the 6 documents and check their checksums
uv run policy-qa index                  # read, clean, cut into passages, embed (about a minute)
```

**The same plain-English question, two ways:**

```powershell
uv run policy-qa find "help for poor families after fuel subsidy removal" --k 2
```

```text
1. (0.51)  2026-2028 MTEF and FSP, page 56
   The discontinuation of fuel subsidy payments, streamlining of waivers and tax expenditures,
   higher crude oil production, rising revenues from tax reforms and lower interest payments are
   expected to reduce the growth of budget deficits and government fiscal pressures. Efforts
   will be geared towards promoting a debt restructuring strategy to free up resources for
   increasing government spending on critical.

2. (0.51)  2026-2028 MTEF and FSP, page 49
   development capital to address gaps in human capital investment. The fuel subsidy and
   exchange rate reforms raised consumer prices and inflationary pressures. To mitigate the
   living-cost shocks of policy reforms, about 15 million households currently receive direct
   cash transfers. Government plans to expand the programme using domestic resources to reach
   additional ultra-poor and vulnerable beneficiaries to further cushion the negative effects of
   economic reforms. Interventions are administered through a robust, transparent, accountable,
   auditable and verifiable system.
```

Semantic search's second result is the cash-transfer programme for 15 million households,
although the passage never uses the words "poor" (only "ultra-poor") or "families". Stage 1's keyword search (`--keyword`)
can only find pages that contain the question's words:

```text
1. (0.43)  2024 Budget Speech: Budget of Renewed Hope, page 2
   4. It is, by now, a matter of recorded history that my very first fiscal intervention as
   President of this great nation was to end the fuel subsidy regime which had proven to be so
   harmful to the overall health of our national economy. The second was to negotiate and
   subsequently present a supplementary budget to enable my government to fund the items needed
   to restore macroeconomic stability and mitigate the harsh impact of subsidy removal.

2. (0.43)  2025-2027 Medium Term Expenditure Framework and Fiscal Strategy Paper, page 16
   The month-on-month headline inflation rate also fell marginally, from 2.31% in June to 2.28%
   in July. Several factors contribute to this persistent inflation including: the lingering
   insecurity in major foodproducing areas, the high cost of transportation driven by rising
   energy costs occasioned by fuel subsidy removal, activities of middlemen in the food
   distribution channels, and the persistence of shocks from legacy infrastructural bottlenecks,
   which remain major drivers of the inflationary pressure.
```

**But is it better overall?** `policy-qa eval` asks both methods 33 golden questions and checks
whether the right page comes back in the top 5. The [questions](data/eval/golden_qa.jsonl) were
written by Claude, the assistant that also built the search, from the documents' text and before
any search was run on them. A script checks each answer against its page.

| Retriever | dev (22 questions) recall@5 | test (11 kept-back questions) recall@5 |
|---|---|---|
| keyword (Stage 1) | 0.77 | 0.64 |
| semantic (MiniLM, 80-word passages) | 0.82 | 0.73 |

(The test column was first reported as 0.55 for both. The final review found that the answer key
missed pages repeating the same fact, and one answer that the next year's document also states;
the corrected numbers are above, and both are in the evaluation file.)

The full story, with MRR and every experiment, is in
[docs/eval/stage-3-part-1.md](docs/eval/stage-3-part-1.md).

### What measuring taught Stage 3

- **The new method lost at first.** With 150-word passages, keyword search beat semantic search
  (0.82 vs 0.68). A long passage mixes several topics into one vector and blurs its meaning.
  Shorter passages (80 words) fixed it on the dev questions.
- **Kept-back questions keep you honest.** On the 11 test questions, which were never used for
  tuning, semantic search scored 0.73 and keyword 0.64, both well below dev. The dev numbers had
  flattered the system.
- **Check the answer key too.** Some documents print the same fact on two pages. The first answer
  key listed only one, so correct results were scored as misses. A test now checks this.
- **Years can trip search up.** Asked for the 2025 security budget, search returns the 2026
  speech: the topic is right but the year is wrong (one clear case so far). Embedding each passage with its
  document's title helped questions that name a year, but hurt the others by as much, so it is
  an option, off by default. The year problem is still open for part 2.
- **Real pages are messy.** The State House pages hide their sidebars and text-size buttons in
  plain `div`s, and one PDF prints the page number inside its running header, so the same
  header is never repeated word for word.

## How it works

```text
Stage 1:  .txt file ─► TextLoader ─► clean_text ─► split_sentences ─► KeywordRetriever ─► ranked hits
                      (encodings)   (page noise)   (Chunks + offsets)  (score + explanation)

Stage 2:  curated CSVs ─► load_budget / load_year_facts ─► to_real_terms ─► top_n / change_between ─► tables, charts
                          (validated: exact sums, no gaps)   (CPI, 2024 prices)  share_of_total / capital_vs_recurrent

Stage 3:  PDFs, web pages ─► PdfLoader / HtmlLoader ─► clean_pages ─► chunk_document ─► MiniLM ─► NumpyVectorStore
          (sources.csv)      (page numbers kept)      (headers)      (80-word passages)  (vectors)  (dot product)
          question ─► SemanticRetriever or KeywordRetriever ─► passages with document + page ─► eval: recall@5, MRR
```

| Module | Job |
|---|---|
| `ingest/text_loader.py` | Read UTF-8, UTF-16 or cp1252 files; clear errors for missing, empty or unreadable files |
| `text/cleaning.py` | Fix line endings, hyphen breaks, page numbers and spacing; remove headers repeated across pages |
| `text/sentences.py` | Split into sentence `Chunk`s whose offsets point back into the text |
| `text/stats.py` | Tokenise, count words, find the most frequent meaningful words |
| `retrieval/keyword.py` | Rank sentences by the share of query words they contain, and say why |
| `ingest/tabular.py` | Load the budget CSVs and reject bad data: missing columns, non-numbers, totals that don't add up, duplicates |
| `analysis/budget.py` | Rankings, changes between years, real terms, shares of the budget, capital vs recurrent |
| `analysis/plots.py` | Bar charts that start at zero and label their units |
| `ingest/corpus.py`, `scripts/fetch_corpus.py` | The document library's sources: official URL, checksum, page count |
| `ingest/pdf_loader.py`, `ingest/html_loader.py` | Read a PDF page by page, or an official web page without its menus and sidebars |
| `text/chunking.py` | Cut pages into passages of whole sentences that never cross a page |
| `retrieval/embeddings.py` | The MiniLM model: text to normalised vectors (loaded from the local copy) |
| `retrieval/vector_store.py`, `retrieval/semantic.py` | Keep the vectors in a NumPy matrix; find the closest passages to a question |
| `evaluation/` | The golden questions, recall@k and MRR, and the side-by-side scoring |
| `pipeline.py` | The only place that knows the order of the steps; builds and loads the saved index |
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

384 tests, 99% line coverage, on Ubuntu and Windows. One slow test, which downloads the real model,
runs only when asked: `uv run pytest -m slow`.

## Documentation

- [Architecture design](docs/design/2026-12-01-architecture-design.md)
- [Plan: foundation + Stage 1](docs/plans/2026-12-01-foundation-and-stage-1.md)
- [Stage 2 design](docs/design/2026-12-25-stage-2-budget-explorer-design.md) and [plan](docs/plans/2026-12-25-stage-2-budget-explorer.md)
- [Stage 2 notebook](notebooks/stage-2-budget-explorer.ipynb)
- [Stage 3 part 1 design](docs/design/2026-12-28-stage-3-part-1-semantic-search-design.md), [plan](docs/plans/2026-12-29-stage-3-part-1-semantic-search.md) and [evaluation](docs/eval/stage-3-part-1.md)
- Learning notes: [Stage 1](docs/learning-notes/stage-1.md), [Stage 2](docs/learning-notes/stage-2.md), [Stage 3 part 1](docs/learning-notes/stage-3-part-1.md)
- [Decision records](docs/decisions/)
- Data sources: [budget tables](data/README.md), [document library](data/corpus/README.md)
