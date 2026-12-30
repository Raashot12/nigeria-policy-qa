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
| 3 | Semantic search over official budget documents, measured against keyword search (part 1); answers with citations (part 2); a LangChain comparison (3b) | ✅ Done |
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

## Stage 3 part 2 demo

**Ask a question in plain English and get a short answer that cites its sources, or an honest
"Not found".** Search (hybrid, below) hands the 20 best passages to Claude, which answers only from them
and cites each one as `[n]`. Every citation is checked against the passages that were sent before
the answer is shown.

```powershell
uv run policy-qa ask "What crude oil benchmark price was proposed for 2025?"
```

```text
A benchmark crude oil price of US$75 per barrel was proposed for 2025 in the 2025-2027 MTEF and
Fiscal Strategy Paper [1]. This is about 3.8% lower than the $77.96 per barrel in 2024 [1]. The
2026-2028 MTEF and FSP also gives the 2025 benchmark as US$75.00 per barrel [3].

Sources:
[1] 2025-2027 Medium Term Expenditure Framework and Fiscal Strategy Paper, page 32
    5.4 Oil Revenue Assumptions 5.4.1 Crude Oil Price Benchmark The assumptions about the prices
    of key commodities, such as oil, gas, minerals, and agricultural pr...
[3] 2026-2028 MTEF and FSP, page 32
    exchange manual. 5.4 Oil Revenue Assumptions 5.4.1 Crude Oil Price Benchmark The assumptions
    about the prices of key commodities, such as oil, gas, and minerals...
```

The figure comes from the right year's document, and the answer even checks it against the next
year's. When the library doesn't hold the answer, nothing is invented:

```powershell
uv run policy-qa ask "What is the 2027 budget for the Nigeria Police?"
```

```text
Not found in the provided documents.
```

**Measured on the golden questions** (`policy-qa eval --answers`), plus 8 questions the library
can't answer:

| | dev (22 questions) | test (11 kept-back questions) |
|---|---|---|
| correct answer | 0.91 | 0.73 |
| cited at least one right place | 1.00 | 1.00 |
| answers that failed the citation or figure check | 0 | 0 |
| unanswerable questions answered "Not found" | 5 of 5 | 3 of 3 |

An answer counts only if every `[n]` points to a passage that was sent **and** every figure in it
appears in a passage it cites. The scoring matches whole numbers and words. All 28 passing answers
were also read by hand, and every one of them is saved in `data/eval/runs/`. The checks don't prove
that every sentence is supported by its passage, only that its citations and figures are.

Every miss but one was a passage that search didn't find, and the model said "Not found" instead
of guessing. The other (q23) was a right answer worded differently from the expected one. Details, the experiment (8 vs 20 passages) and what to improve next are in
[docs/eval/stage-3-part-2.md](docs/eval/stage-3-part-2.md).

### Using it yourself

- **Sign in once** with Anthropic's `ant` tool: `ant auth login` (on Windows, install it with
  `go install github.com/anthropics/anthropic-cli/v2/cmd/ant@latest`), or set `ANTHROPIC_API_KEY`
  in your own terminal. No key is ever stored in this project.
- **Cost:** roughly 2-4 US cents per answered question with the default model (Claude Opus 5.5) and
  20 passages (an estimate, not a measured bill). `POLICY_QA_LLM_MODEL=claude-haiku-5-5` is far cheaper. A question the library clearly
  can't answer gets "Not found" without calling the model at all. `eval --answers` shows the number
  of calls and asks before spending anything.
- **Privacy:** each question and its passages are sent to Anthropic. The passages come from public
  government documents.

## Hybrid search

**Search now combines two methods.** Meaning-based (semantic) search finds the same idea in
different words. **BM25** keyword search finds rare, exact words such as "GIFMIS" or "not later
than", and weighs a rare word more than a common one like "budget". Their two rankings are merged
with **reciprocal rank fusion**: a passage scores `1/(60 + rank)` from each method that found it, so
passages near the top of both lists win. Both are built by hand in `retrieval/bm25.py` and
`retrieval/hybrid.py`.

```powershell
uv run policy-qa find "By what date must ministries submit their 2025 budgets online?" --k 3
uv run policy-qa find "..." --method semantic   # or bm25, keyword, to compare
uv run policy-qa eval --retriever all           # all four side by side (free)
```

Each hybrid result says why it was found, for example `[semantic #4, bm25 #1]`. Hybrid is the
default for `find`, `ask` and `eval --answers`.

| Answers, kept-back test questions (11) | semantic search | **hybrid search** |
|---|---|---|
| correct | 0.73 | **0.91** |
| gave up wrongly ("not found") | 3 | **1** |
| failed the citation or figure check | 0 | 0 |
| unanswerable questions answered "Not found" | 3 of 3 | 3 of 3 |

It's a small sample (11 questions, 2 of them changed), but consistent with the dev questions. Hybrid
search did make one dev question worse (q04, whose right page fell out of the model's 20 passages).
Details and the dev numbers: [docs/eval/hybrid-search.md](docs/eval/hybrid-search.md).

## Stage 3b: the same thing with LangChain

LangChain is a popular toolkit for building this kind of app. To see what it saves and what it costs,
Stage 3b builds search and answers a second time with LangChain's parts, and gives both versions the same
questions, prompt, Claude settings and answer checks.

| | ours | LangChain |
|---|---|---|
| correct, dev questions (22) | **20** | 19 |
| correct, kept-back test questions (11) | **10** | 8 |
| unanswerable questions answered "Not found" (8) | 8 | 8 |
| lines of code, search and answers | 475 | **234** |

LangChain's search scored **higher** than ours on the dev questions, then **lower** on the test questions.
Its default keyword search splits text only on spaces, so capital letters and attached punctuation
("security?") stop words matching. That explains the two lost answers and part of the search gap.
Three of the 11 test questions also helped motivate our hybrid search, so the test favours ours a
little. This compares LangChain's defaults with a pipeline tuned on these documents, on a small set
of questions.
Details: [docs/eval/langchain-comparison.md](docs/eval/langchain-comparison.md).

```powershell
uv sync --extra langchain
uv run policy-qa index --langchain
uv run policy-qa find "electronic money transfer levy" --method langchain
$env:POLICY_QA_BACKEND = "langchain"    # use it for ask, find and eval --answers
Remove-Item Env:POLICY_QA_BACKEND       # back to our own
```

## How it works

```text
Stage 1:  .txt file ─► TextLoader ─► clean_text ─► split_sentences ─► KeywordRetriever ─► ranked hits
                      (encodings)   (page noise)   (Chunks + offsets)  (score + explanation)

Stage 2:  curated CSVs ─► load_budget / load_year_facts ─► to_real_terms ─► top_n / change_between ─► tables, charts
                          (validated: exact sums, no gaps)   (CPI, 2024 prices)  share_of_total / capital_vs_recurrent

Stage 3:  PDFs, web pages ─► PdfLoader / HtmlLoader ─► clean_pages ─► chunk_document ─► MiniLM ─► NumpyVectorStore
          (sources.csv)      (page numbers kept)      (headers)      (80-word passages)  (vectors)  (dot product)
          question ─► SemanticRetriever or KeywordRetriever ─► passages with document + page ─► eval: recall@5, MRR
          ask: 20 passages ─► below 0.47? "Not found" ─► build_prompt ─► Claude ─► check [n] citations ─► Answer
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
| `retrieval/bm25.py`, `retrieval/hybrid.py` | BM25 keyword search; merge rankings with reciprocal rank fusion (the default search) |
| `generation/prompts.py`, `generation/llm.py` | The numbered-source prompt and its rules; the Claude client, with one-line errors |
| `generation/answer.py` | Find the `[n]` citations and check each one against the passages that were sent |
| `evaluation/` | The golden questions, recall@k and MRR, answer scoring, and the side-by-side tables |
| `integrations/langchain/` | The same search and answers built with LangChain (optional extra) |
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

589 tests on Ubuntu and Windows. None of them calls the paid Claude API: they use
a scripted fake model. Two tests run only when asked: `uv run pytest -m slow` downloads the real
embedding model, and `uv run pytest -m live` asks Claude Haiku one question (a fraction of a cent).

## Documentation

- [Architecture design](docs/design/2026-12-01-architecture-design.md)
- [Plan: foundation + Stage 1](docs/plans/2026-12-01-foundation-and-stage-1.md)
- [Stage 2 design](docs/design/2026-12-25-stage-2-budget-explorer-design.md) and [plan](docs/plans/2026-12-25-stage-2-budget-explorer.md)
- [Stage 2 notebook](notebooks/stage-2-budget-explorer.ipynb)
- [Stage 3 part 1 design](docs/design/2026-12-28-stage-3-part-1-semantic-search-design.md), [plan](docs/plans/2026-12-29-stage-3-part-1-semantic-search.md) and [evaluation](docs/eval/stage-3-part-1.md)
- [Stage 3 part 2 design](docs/design/2026-12-29-stage-3-part-2-answers-design.md), [plan](docs/plans/2026-12-30-stage-3-part-2-answers.md) and [evaluation](docs/eval/stage-3-part-2.md)
- [Hybrid search design](docs/design/2026-12-30-hybrid-search-design.md), [plan](docs/plans/2026-12-30-hybrid-search.md) and [evaluation](docs/eval/hybrid-search.md)
- [Stage 3b design](docs/design/2026-12-30-stage-3b-langchain-design.md), [plan](docs/plans/2026-12-30-stage-3b-langchain.md) and [comparison](docs/eval/langchain-comparison.md)
- Learning notes: [Stage 1](docs/learning-notes/stage-1.md), [Stage 2](docs/learning-notes/stage-2.md), [Stage 3 part 1](docs/learning-notes/stage-3-part-1.md), [Stage 3 part 2](docs/learning-notes/stage-3-part-2.md), [Stage 3b](docs/learning-notes/stage-3b.md)
- [Decision records](docs/decisions/)
- Data sources: [budget tables](data/README.md), [document library](data/corpus/README.md)
