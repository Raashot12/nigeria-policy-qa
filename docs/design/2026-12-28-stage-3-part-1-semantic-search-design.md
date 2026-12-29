# Stage 3, part 1: Semantic search and evaluation (design)

**Date:** 2026-12-28 · **Status:** Draft for approval · **Parent design:** [architecture design](2026-12-01-architecture-design.md) §8 "Stage 3"

---

## 1. Intent: what and why

Stage 1 searched one speech by exact keywords: "subsidy" does not find "subsidies", and "money for
schools" finds nothing at all. Part 1 of Stage 3 makes the project **search a small library of official
budget documents by meaning**, and **measure** how good that search is.

Why (from the parent design and the owner's decisions):

1. **Learning.** The owner learns the core of modern search and RAG by building each piece by hand:
   - reading PDFs page by page;
   - cutting text into passages (chunking);
   - embeddings, meaning text turned into vectors;
   - cosine similarity with NumPy;
   - search evaluation with recall@k, MRR, and a set of questions kept back for a final check.
2. **Portfolio.** "I built semantic search from scratch and measured that it beats keyword search by X"
   is a stronger claim than "I used a library". The numbers come from a committed evaluation.
3. **Usefulness.** Part 2 adds written answers. Those answers are only as good as the passages search
   finds, so search is built and measured first.

Stage 3 has three parts, each with its own design or plan, done in order:
1. **Part 1** (this document): semantic search and evaluation. No language model.
2. **Part 2:** answers with citations, written by a language model. The model choice the parent design
   deferred is made then.
3. **Stage 3b:** the LangChain comparison (parent design §8).

## 2. Decisions taken by the owner (2026-12-28)

| Decision | Choice |
|---|---|
| Split | Stage 3 in three parts, in the order above |
| What to search | **The budget speeches plus 2–3 official explainers** (option B): 2024, 2025 and 2026 budget speeches; and, for example, the federal Citizens' Budget, the 2026–2028 MTEF/Fiscal Strategy Paper and the Budget Call Circular. Not large policy plans such as the National Development Plan |
| How | **The parent design's way:** `all-MiniLM-L6-v2` embeddings and a plain NumPy vector store. No vector database, no paid embedding service |
| Speeches published only as web pages | **Allowed** when the page is on an official government site (after the builder check). A web page has no pages, so its results show "web page" instead of a page number |
| Too few documents | **Accept down to a floor:** explainers may also include other official plain-language documents (for example an Appropriation Act's Explanatory Memorandum, or another year's Budget Call Circular). Go ahead with **at least 4 documents and about 100 pages**; below that, stop and ask the owner |

## 3. Goals, non-goals, anti-goals

**Goals**
- A small, documented library of official documents: 5–8 text PDFs or official web pages, about
  150–500 pages in total (floor: 4 documents, about 100 pages; §6.1).
- A PDF loader that keeps page numbers, and passages that each belong to exactly one page.
- A `SemanticRetriever` that satisfies the existing `Retriever` protocol, so it can replace
  `KeywordRetriever` without changing anything else.
- An index built once by `policy-qa index`, saved to disk and reused, not rebuilt on every search.
- `policy-qa find "question"`, which returns ranked passages, each with document, page and score.
- A golden set of **at least 30** questions with expected document and page(s), and
  `policy-qa eval`, which scores keyword search and semantic search side by side.

**Non-goals**
- Written answers, prompts, any language model, and the "Not found in the provided documents" rule.
  All of these are part 2.
- LangChain (Stage 3b), FAISS or any vector database, hybrid search and re-ranking. Each could be a
  measured experiment later.
- OCR of scanned PDFs (parent non-goal), tables inside PDFs (parent §6.5), and documents uploaded by a
  user (Stage 4).
- Training or fine-tuning a model.

**Anti-goals** (failure even if it "works")
- A search result without its document and page, or with a page that is wrong. The page shown must be
  the page where the passage really is.
- A document in the library that is not from an official government source, or that cannot be traced
  to a URL and a checksum.
- Evaluation numbers that flatter the system:
  - questions written by looking at what the search returns;
  - changes tuned against the final-check questions;
  - a metric that counts a wrong page as right.
- Tests that download a model or reach the internet.
- Code the owner cannot explain line by line, in particular the similarity maths.

## 4. Constraints

- Python 3.12, `uv`, and the five checks:
  - `pytest` (coverage ≥ 85%), `ruff check`, `ruff format --check`, `mypy src`, `lint-imports`;
  - CI runs them on Ubuntu and Windows.
- Layer rule (parent §6.1, `pyproject.toml`):
  - `ingest`, `text`, `retrieval` and `generation` sit in one layer and import only `core`;
  - `evaluation` sits above `pipeline`, and the CLI sits on top.
- CPU only: no graphics card is assumed, locally or in CI.
- `budgetoffice.gov.ng` is sometimes unreachable: it timed out on 2026-12-28 but worked on 2026-12-25.
  Collecting documents must not depend on it being up at a given moment.
- The owner is a learner: each owner task is small, has spec tests, and is explained step by step.
- `sentence-transformers` pulls in PyTorch, a download of a few hundred MB. The model itself is about 90 MB.

## 5. Approaches considered

| Approach | Trade-off | Outcome |
|---|---|---|
| **MiniLM embeddings + NumPy cosine similarity** | Every step is visible and testable; free; runs on CPU; a few thousand passages search in milliseconds | **Chosen** (parent design; confirmed by the owner) |
| A vector database (FAISS, Chroma) | Hides the similarity search the owner is here to learn; built for millions of vectors, not thousands | Rejected for now; possible measured experiment later |
| A paid embedding service (hosted API) | Needs an account and a key and costs money; no gain at this size; tests would need network mocks | Rejected |

## 6. The document library (corpus)

### 6.1 Rules

- **Official sources only:** a federal government website such as `budgetoffice.gov.ng`,
  `finance.gov.ng`, the budget and economic planning ministry, `statehouse.gov.ng` or
  `nass.gov.ng`.
- **No substitutes:** news copies, BudgIT analyses and other secondary versions are not used, even
  when the official copy can't be found. A missing document is recorded as a gap, never replaced.
- **Text PDFs, or official web pages.**
  - A PDF passes when the loader extracts readable text from most of its pages. A scanned document is
    left out, as the 2024 Appropriation Act was.
  - A web page (for a speech published only that way) is saved as `.html` from the official site and
    counts as one page.
- **Coverage:**
  - years 2024–2026;
  - at least the budget speeches for which an official PDF exists;
  - at least two explainer-type documents;
  - in total, 5–8 documents and about 150–500 pages;
  - **floor:** at least 4 documents and about 100 pages, counting the other official explainers
    allowed in §2. Below the floor, collection stops and the owner decides.

### 6.2 Files

| Path | In git? | Contents |
|---|---|---|
| `data/corpus/sources.csv` | **Yes** | One row per document: `doc_id` (e.g. `budget_speech_2026`), `title`, `year`, `publisher`, `format` (`pdf` or `html`), `url`, `sha256`, `pages`, `fetched` (date) |
| `data/corpus/README.md` | **Yes** | What each document is, why it was chosen, gaps (documents looked for and not found) |
| `data/raw/corpus/<doc_id>.pdf` or `.html` | No (`data/raw/` is ignored, as in Stage 2) | The documents themselves |
| `scripts/fetch_corpus.py` | Yes | Downloads any missing PDF from `sources.csv` and checks every PDF's checksum. If a site is down, the owner downloads by browser into `data/raw/corpus/`, and the script only checks |

Collecting: **Claude** searches for candidates and proposes the list with URLs. **The owner** downloads
each one in a browser, opens it, and confirms it is the right document and is real text (selectable).
The script then records the checksum and page count.

## 7. How it works

```
PDF ─► PdfLoader ─► Document (pages) ─► chunk_document ─► Chunks (one page each)
     ─► Embedder.embed ─► vectors ─► NumpyVectorStore ─► saved index (data/index/)

question ─► Embedder.embed ─► NumpyVectorStore.search(k) ─► SearchHits (document, page, score)
```

- **Web pages:** `HtmlLoader` (Claude) keeps the page's main text (paragraphs and headings, without
  menus, scripts or footers) as a one-page `Document`, page 1. The CLI and evaluation show it as
  "web page", and the golden set uses `pages: [1]` for it.
- **Pages:**
  - `Document.text` is the page texts joined in order, and every `Page` keeps its number.
  - Page numbers are **PDF page numbers**: 1 is the first page of the file, which is what a PDF viewer
    shows. They are not the numbers printed on the paper. The golden set uses the same numbering.
- **Cleaning** (Claude's call, after the builder check):
  - `PdfLoader` returns the raw page texts. A new `clean_pages(document) -> Document` (owner, in
    `text/cleaning.py`) builds the cleaned `Document` that chunking uses.
  - **Running headers and footers are found across the whole document.** A line that appears on at
    least half the pages (and on at least 3) is removed from every page. Stage 1's rule 4 counts within
    the text it is given, so per page it would never fire.
  - Then Stage 1's `clean_text` runs on each page for everything else, such as page-number lines,
    hyphenation and spaces.
  - A sentence split by a page break stays split, as two pieces on their own pages. That is accepted:
    keeping every passage on one exact page matters more.
  - Chunk offsets point into the **cleaned** `Document.text`.
- **Chunks:**
  - A chunk is a run of whole sentences (Stage 1's `split_sentences`) that never crosses a page
    boundary, so its page is exact.
  - Its `start_char`/`end_char` point into `Document.text`, which keeps the existing rule
    `text[start_char:end_char] == chunk.text`.
  - `chunk_id` is `"<doc_id>:p<page>:c<n>"`.
  - Size and overlap are settings, tuned by evaluation. The starting point is about 120–200 words with
    one sentence of overlap.
- **Embeddings:**
  - The `Embedder` protocol from the parent design is added to `core/interfaces.py`:
    `embed(texts) -> np.ndarray`, with shape `(n, dim)` and each row of length 1 (normalised).
  - Because rows are normalised, cosine similarity is a plain dot product, which the owner implements
    and can explain.
- **Results:** each `SearchHit.explanation` reads `"similarity 0.71"`. The CLI shows the document title,
  the page, the score and the passage.
- **Index on disk:** `data/index/` (ignored by git) holds:
  - `embeddings.npy`;
  - `chunks.jsonl`;
  - `manifest.json`, which records the model name, the chunk settings and each document's checksum.

  If any of those has changed, `find` and `eval` stop with
  `Error: the index is out of date: run policy-qa index`. They never search a stale index silently.
- **Commands:**
  - `policy-qa index` builds the index.
  - `policy-qa find "QUESTION" [--k 5] [--keyword]` uses the semantic search by default. `--keyword`
    runs Stage 1's `KeywordRetriever` over the **same passages**, so the two are compared fairly.
  - The existing `policy-qa search FILE WORDS` (Stage 1) is unchanged.

## 8. The golden set and evaluation

- **File:** `data/eval/golden_qa.jsonl`, committed. One JSON object per line:
  - `id`;
  - `question`;
  - `doc_id`;
  - `pages`: a list of numbers; a hit on any of them counts;
  - `evidence`: a short quote from the expected page, so anyone can check the entry;
  - `split`: `"dev"` or `"test"`.
- **Writing it (owner):**
  - **At least 30 questions**, written by reading the documents, **before** running the search on them.
  - Every document has at least 3 questions.
  - At least a third of the questions use **different words** from the document ("money for schools"
    for "education allocation"), and some use the document's own words. Otherwise the test would
    favour one search method.
  - **Two thirds are `dev`:** used freely while improving the system.
  - **One third are `test`:** kept back and scored only at the end of part 1, to show whether the
    improvements were real or only fitted to the dev questions.
  - Claude may review entries for checkability (is the evidence really on that page?) but does not
    write the questions.
- **Scoring:**
  - A result is **correct** when its `doc_id` matches and its page is in `pages`.
  - **recall@5:** the share of questions with at least one correct result in the top 5.
  - **MRR:** the mean over questions of 1 ÷ the rank of the first correct result, counting 0 when none
    is in the top 10.
- **Output:** `policy-qa eval [--retriever keyword|semantic|both] [--split dev|test]` prints a table:

  ```text
  Retriever   Questions  recall@5   MRR
  keyword         20        ...      ...
  semantic        20        ...      ...
  ```

  `--details` lists each question that was missed, with what was found instead.
- **Record:** results go into a committed `docs/eval/stage-3-part-1.md`. It holds the first baseline
  (keyword vs semantic, dev split), then each change tried (for example chunk size) with its numbers,
  and finally the one `test` score. Targets are set after the baseline (parent design §8).

## 9. Architecture: what goes where

| Module | Owner / Claude | Job |
|---|---|---|
| `core/interfaces.py` | Claude | Add `Embedder` (§7) |
| `ingest/pdf_loader.py` | **Owner** | `PdfLoader.load(path) -> Document` with pages (pypdf); `DocumentLoadError` for a missing file, an encrypted PDF, or one with no extractable text ("scanned?") |
| `text/cleaning.py` (add to it) | **Owner** | `clean_pages(document) -> Document` (§7 cleaning rules); `clean_text` is unchanged |
| `text/chunking.py` | **Owner** | `chunk_document(doc, *, max_words, overlap_sentences) -> list[Chunk]` (§7 rules) |
| `retrieval/vector_store.py` | **Owner** | `NumpyVectorStore`: `add(vectors, ids)`, `search(query_vector, k) -> list[tuple[str, float]]` by dot product; `save(dir)` / `load(dir)` |
| `retrieval/semantic.py` | **Owner** | `SemanticRetriever(embedder, store)`: satisfies `Retriever` (`index`, `search`) |
| `ingest/html_loader.py` | Claude | `HtmlLoader.load(path) -> Document`: an official saved web page as one page (§7) |
| `retrieval/embeddings.py` | Claude | `SentenceTransformerEmbedder(model_name)`: loads the model on first use, returns normalised vectors |
| `evaluation/metrics.py` | **Owner** | `is_correct(hit, question)`, `recall_at_k(...)`, `reciprocal_rank(...)`, `mrr(...)` |
| `evaluation/dataset.py` | Claude | `load_golden(path)`: reads and validates the JSONL (required fields, known `doc_id`, `split` value) |
| `evaluation/run_eval.py` | Claude | Runs a golden set against a retriever and returns a report |
| `pipeline.py` | Claude | `build_index(...)`, `load_index(...)` (with the out-of-date check), `find(question, k, backend)` |
| `cli.py`, `config.py` | Claude | `index`, `find` and `eval` commands. Settings: `embedding_model`, `chunk_max_words`, `chunk_overlap_sentences`, `index_dir`, `corpus_dir` |
| `scripts/fetch_corpus.py`, `data/corpus/*` | Claude (owner downloads and confirms) | §6 |
| Test fakes and fixtures | Claude | `FakeEmbedder` (fast, deterministic: shared words give similar vectors), a tiny two-page text PDF, a tiny golden file |

**Dependencies (Claude):** `pypdf`, `numpy` and `sentence-transformers` as runtime dependencies, with
PyTorch's **CPU-only** build so nobody downloads graphics-card libraries. A `slow` pytest marker
covers the one real-model test, which is skipped unless asked for.

## 10. Testing and verification

- **Spec tests first**, as in Stages 1–2: Claude writes failing tests for each owner module, and the
  owner implements until they pass.
- **The owner writes the tests** for `evaluation/metrics.py`, with guidance, before implementing it. The
  owner's share of tests keeps growing (parent design).
- **No downloads in tests:**
  - All tests use `FakeEmbedder` and the tiny fixture PDF.
  - One `slow` test loads the real model locally, to check that vectors are normalised and that
    similar sentences score higher than unrelated ones.
- **CI** runs the whole chain end to end on the fixtures: index, find and eval on a tiny golden file.
  The real corpus and model are not in CI.
- **The real evaluation** runs locally, and its results are recorded in `docs/eval/stage-3-part-1.md` (§8).
- All five checks stay green; coverage stays ≥ 85%.

## 11. Success: what "done" looks like

- `data/corpus/` documents 5–8 official documents (at least the §6.1 floor), with checksums and recorded gaps, and
  `fetch_corpus.py` verifies them.
- `uv run policy-qa index` builds the index. `uv run policy-qa find "how much is the 2026 capital budget?"`
  returns passages with title, page and score, and `--keyword` gives the Stage 1 comparison.
- The golden set has ≥ 30 questions, and `policy-qa eval --retriever both` runs on it.
- `docs/eval/stage-3-part-1.md` shows the keyword-vs-semantic baseline, **at least one** change tried
  and judged against it, and the final `test` score.
- README gets a "Stage 3 part 1 demo" section, there is a learning note `docs/learning-notes/stage-3-part-1.md`,
  and the tag `stage-3-part-1`.

## 12. Decided vs left to the builder

**Decided:** everything in §2, including web-page speeches and the corpus floor; the corpus rules in §6.1; one page per chunk; PDF page numbering;
recall@5 and MRR as defined in §8, with a dev/test split; the owner/Claude split in §9; no network in tests.

**Calls made by Claude (the owner may override):**
- PDFs stay out of git, with checksums in `sources.csv`;
- the owner downloads by browser when a site is down;
- a new `find` command, leaving Stage 1's `search` unchanged;
- `--keyword` runs over the same passages;
- the index lives on disk, with the out-of-date check;
- the starting chunk size of 120–200 words with one sentence of overlap;
- the dev/test split of two thirds and one third;
- at least a third of the questions in different words;
- the owner writes the metrics tests;
- the CPU-only PyTorch build;
- results recorded in `docs/eval/`;
- the tag name.

**Left to the builder:**
- exact signatures beyond those named, and internal helpers;
- the `FakeEmbedder` method;
- the fixture PDF's contents;
- the output layout beyond the fields named;
- the task order in the plan.
