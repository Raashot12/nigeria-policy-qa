# Policy & Budget Q&A Assistant

[![CI](https://github.com/Raashot12/nigeria-policy-qa/actions/workflows/ci.yml/badge.svg)](https://github.com/Raashot12/nigeria-policy-qa/actions/workflows/ci.yml)

Ask questions about Nigerian policy documents and budgets, and get answers **with sources**.
It's a learn-by-building machine learning project built in four stages: text processing,
then pandas budget analysis, then semantic search with retrieval-augmented generation (RAG),
then a deployed web app.

| Stage | What it adds | Status |
|---|---|---|
| 1 | Load, clean and split speeches; word statistics; explainable keyword search | ✅ Done |
| 2 | Budget tables with pandas (allocations by sector and year) | Next |
| 3 | Semantic search and RAG answers with citations (plus a LangChain comparison) | Planned |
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

## How it works

```text
.txt file ─► TextLoader ─► clean_text ─► split_sentences ─► KeywordRetriever ─► ranked hits
            (encodings)   (page noise)   (Chunks + offsets)  (score + explanation)
```

| Module | Job |
|---|---|
| `ingest/text_loader.py` | Read UTF-8, UTF-16 or cp1252 files; clear errors for missing, empty or unreadable files |
| `text/cleaning.py` | Fix line endings, hyphen breaks, page numbers, headers and footers, and spacing |
| `text/sentences.py` | Split into sentence `Chunk`s whose offsets point back into the text |
| `text/stats.py` | Tokenise, count words, find the most frequent meaningful words |
| `retrieval/keyword.py` | Rank sentences by the share of query words they contain, and say why |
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

115 tests, 100% line coverage, on Ubuntu and Windows.

## Documentation

- [Architecture design](docs/design/2026-12-01-architecture-design.md)
- [Plan: foundation + Stage 1](docs/plans/2026-12-01-foundation-and-stage-1.md)
- [Decision records](docs/decisions/)
- [Data sources](data/README.md)
