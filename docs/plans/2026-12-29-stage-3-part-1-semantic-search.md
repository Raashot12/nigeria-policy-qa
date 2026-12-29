# Stage 3 part 1 (Semantic search and evaluation) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Mixed ownership (as in Stages 1–2):**
> - Tasks marked **[Claude]** are implemented by Claude.
> - Tasks marked **[You]** are implemented by the project owner. For those, Claude does only the steps labelled *(Claude)*: spec tests and a stub that raises `NotImplementedError`, on the task branch. The owner implements, guided step by step, and Claude merges once all checks are green.
> - **Claude must not write the implementation of a [You] task unless the owner explicitly asks.**

**Goal:** Search a small library of official Nigerian budget documents by meaning, with every result showing its document and page, and measure that search against Stage 1's keyword search on a golden set of at least 30 questions.

**Architecture:**
- **Building the index:** PDFs (and official web pages) are loaded page by page, cleaned across the whole document, and cut into passages that never cross a page. The passages are embedded with MiniLM into normalised vectors, kept in a plain NumPy store and saved to `data/index/`.
- **Searching:** `SemanticRetriever` satisfies the existing `Retriever` protocol, so `KeywordRetriever` and it are interchangeable.
- **Scoring:** `evaluation/` scores either retriever on `data/eval/golden_qa.jsonl`.
- **Commands:** `pipeline.py` and `cli.py` stay thin and add `index`, `find` and `eval`.

**Tech Stack:** Python 3.12, uv, pypdf, numpy, sentence-transformers (`all-MiniLM-L6-v2`) on CPU-only PyTorch, fpdf2 (dev, test fixtures only), pytest, ruff, mypy, import-linter, Typer.

**Spec:** `docs/design/2026-12-28-stage-3-part-1-semantic-search-design.md` (parent: `docs/design/2026-12-01-architecture-design.md`)

## Global Constraints

- **Everything in the Stage 1 and 2 Global Constraints still holds:**
  - Python ≥ 3.12, `uv` only, layers enforced by `lint-imports`, ruff line length 100.
  - A branch per task. Merge only when all five checks pass: `uv run pytest` (coverage ≥ 85%), `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy src` and `uv run lint-imports`.
  - Claude's commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- **Page numbers are PDF page numbers:** 1 is the first page of the file. A web page is one page, number 1, and is *shown* as "web page".
- **Every chunk lies on exactly one page.** Chunk offsets point into the **cleaned** `Document.text`, and `document.text[c.start_char:c.end_char] == c.text`.
- **Vectors:** `Embedder.embed(texts)` returns a `float32` array of shape `(len(texts), dim)` whose rows have length 1. Similarity is the dot product.
- **No network in tests:** tests never download a model or reach the internet. They use `FakeEmbedder` and the fixtures. The one real-model test is marked `slow` and does not run by default.
- **Only official government sources go in the library.** A missing document is recorded as a gap, never replaced with a news copy.
- **Errors:**
  - Bad or missing files and an absent or out-of-date index raise `DataValidationError` or `DocumentLoadError`.
  - A bad request (an empty query, `k < 1`, an unknown split) raises `QueryError`.
  - All of them are `PolicyQAError`s, so the CLI prints `Error: …` and exits 1, never a traceback.
- **CLI output is ASCII only**, as in Stage 2:
  - passage text is turned into ASCII before printing: `₦`→`N`, curly quotes → straight quotes, en and em dashes → `-`, anything else → `?`;
  - `--help` and all other output stay ASCII.
- **The golden set** (`data/eval/golden_qa.jsonl`) is **written by the owner from reading the documents**. It is never generated from search results, and its `test` questions are scored only in Task 12.

## Review Focus

1. **`find` or `eval` before `policy-qa index` has ever run** must print `Error: no index yet: run policy-qa index` and exit 1, not a traceback or an empty result. → test in Task 9.
2. **An index built, then a document or a chunk setting changed** must print `Error: the index is out of date: run policy-qa index` and exit 1, never search stale passages. → test in Task 9.
3. **A blank or picture-only page in the middle of a text PDF** (a cover, a chart) gives no passages, and the pages after it keep their real numbers. → tests in Tasks 3 and 5.
4. **A query with no words** (`"???"`, `"   "`) or `--k 0` is refused with `Error:`, exit 1, for **both** backends. Embedding an empty query would otherwise still return "results". → tests in Tasks 7 and 9.
5. **Passages containing `₦`, curly quotes or dashes**, printed on a cp1252 Windows console or into a pipe, are printed in ASCII instead of crashing. → test in Task 9.

---

## File Map

| File | Owner | Responsibility |
|---|---|---|
| `pyproject.toml`, `uv.lock`, `.gitignore`, `.github/workflows/ci.yml` | Claude | Dependencies (CPU-only torch), `slow` tests off by default, `data/index/` ignored, uv cache in CI |
| `src/policy_qa/core/interfaces.py` | Claude | `Embedder` protocol |
| `src/policy_qa/config.py` | Claude | `embedding_model`, `chunk_max_words`, `chunk_overlap_sentences`; `corpus_dir`, `index_dir`, `golden_path` derived from `data_dir` |
| `tests/fakes.py`, `tests/fixtures/*`, `tests/fixtures/make_fixtures.py`, `tests/conftest.py` | Claude | `FakeEmbedder`; fixture PDFs, web page, sources and golden files |
| `src/policy_qa/ingest/corpus.py` | Claude | `SourceEntry`, `load_sources` |
| `scripts/fetch_corpus.py`, `data/corpus/sources.csv`, `data/corpus/README.md` | Claude (**You** download and confirm) | The library and its provenance |
| `data/eval/golden_qa.jsonl` | **You** | ≥ 30 questions |
| `src/policy_qa/evaluation/dataset.py` | Claude | `GoldenQuestion`, `load_golden` |
| `src/policy_qa/ingest/pdf_loader.py` | **You** | `PdfLoader` |
| `src/policy_qa/text/cleaning.py` (add to it) | **You** | `clean_pages` |
| `src/policy_qa/text/chunking.py` | **You** | `chunk_document` |
| `src/policy_qa/retrieval/vector_store.py` | **You** | `NumpyVectorStore` |
| `src/policy_qa/retrieval/semantic.py` | **You** | `SemanticRetriever` |
| `src/policy_qa/retrieval/embeddings.py`, `src/policy_qa/ingest/html_loader.py` | Claude | `SentenceTransformerEmbedder`, `HtmlLoader` |
| `src/policy_qa/pipeline.py`, `src/policy_qa/cli.py` | Claude | `build_index`, `load_index`, `find`; `index` and `find` commands |
| `src/policy_qa/evaluation/metrics.py` (+ its tests) | **You** | `first_correct_rank`, `recall_at_k`, `reciprocal_rank`, `mrr` |
| `src/policy_qa/evaluation/run_eval.py`, `eval` command | Claude | `run_eval`, `EvalReport` |
| `docs/eval/stage-3-part-1.md` | Claude records, **You** decide | Baseline, experiments, the final test score |
| `README.md`, `docs/learning-notes/stage-3-part-1.md` | Claude / **You** | Demo and learning note |

### Shared test data (Task 1)

- **`tests/fixtures/sample_report.pdf`**: 4 pages, made by `make_fixtures.py` with fpdf2.
  - Pages 1, 3 and 4 have the header line `Federal Budget Office` and the footer line `Page N`. Page 2 is completely blank.
  - Page 1: `2026 Budget Summary` (heading line), then `The 2026 budget allocates more money to schools and universities. Teachers will receive new training.`
  - Page 3: `Primary health care centres will be renovated in every state. Hospitals will receive new equipment.`
  - Page 4: `Road construction continues on the coastal highway. Bridges will be repaired before the rainy season.`
- **`tests/fixtures/encrypted.pdf`**: one text page, encrypted with the password `secret` (pypdf).
- **`tests/fixtures/image_only.pdf`**: two blank pages, which stand in for a scanned document.
- **`tests/fixtures/sample_speech.html`**: `<nav>Home | About</nav>`, `<h1>2026 Budget Speech</h1>`, then two `<p>`s:
  - `The budget sets aside ₦3.5 trillion for “critical” infrastructure – roads and rail.`
  - `Security spending rises to protect farmers.`
  - then `<script>var x = 1;</script>` and `<footer>Copyright State House</footer>`.
- **`tests/fixtures/corpus/sources.csv`**: rows for `sample_report` (pdf, 4 pages) and `sample_speech` (html, 1 page), with their real sha256. Copies of the two files sit beside it, as the CLI tests' corpus.
- **`tests/fixtures/golden_sample.jsonl`**: 4 questions:
  - `q1` "money for schools" → `sample_report` page 1, `dev`;
  - `q2` "hospital equipment" → page 3, `dev`;
  - `q3` "repairing bridges" → page 4, `test`;
  - `q4` "spending on security" → `sample_speech` page 1, `dev`.

---

### Task 1 [Claude]: Dependencies, settings, `Embedder` and test fakes

**Files:**
- Modify: `pyproject.toml`, `uv.lock`, `.gitignore`, `.github/workflows/ci.yml`, `src/policy_qa/core/interfaces.py`, `src/policy_qa/config.py`, `tests/conftest.py`.
- Create: `tests/fakes.py`, `tests/fixtures/make_fixtures.py` and the files in "Shared test data".
- Test: `tests/unit/core/test_interfaces.py`, `tests/unit/test_config.py`, `tests/unit/test_fakes.py`.

**Interfaces, Produces:**
- `Embedder(Protocol)`: `embed(self, texts: Sequence[str]) -> npt.NDArray[np.float32]`. It is `@runtime_checkable`.
- `Settings`:
  - fields: `embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"`, `chunk_max_words: int = 150` (≥ 20), `chunk_overlap_sentences: int = 1` (≥ 0);
  - properties: `corpus_dir = data_dir / "corpus"`, `raw_corpus_dir = data_dir / "raw" / "corpus"`, `index_dir = data_dir / "index"`, `golden_path = data_dir / "eval" / "golden_qa.jsonl"`.
- `tests.fakes.FakeEmbedder(dim: int = 64)`:
  - Each `tokenize(text)` word adds 1 at position `zlib.crc32(word.encode()) % dim`, and the row is then normalised.
  - Text with no words gives a zero row.
  - The result is deterministic, and texts that share words score higher.
- Fixtures: `sample_pdf_path`, `encrypted_pdf_path`, `image_only_pdf_path`, `sample_html_path`, `fixture_corpus_dir`, `golden_sample_path`.

- [ ] **Step 1: Write the failing tests:**
  - `test_fake_embedder_is_an_embedder`: `isinstance(FakeEmbedder(), Embedder)`.
  - `test_fake_embedder_rows_are_unit_length`: `np.allclose(np.linalg.norm(v, axis=1), 1)` for two texts.
  - `test_fake_embedder_shared_words_score_higher`: `v("schools money") · v("money for schools")` > `v("schools money") · v("road bridges")`.
  - `test_settings_derive_paths_from_data_dir`, with `POLICY_QA_DATA_DIR=/x`: `index_dir == Path("/x/index")`.
- [ ] **Step 2: Run** `uv run pytest tests/unit -v`. Expected: FAIL (ImportError).
- [ ] **Step 3: Implement.**
  - Add the dependencies:
    - `uv add pypdf numpy sentence-transformers`;
    - torch from an explicit `pytorch-cpu` index (`https://download.pytorch.org/whl/cpu`) via `[tool.uv.sources]`;
    - `uv add --dev fpdf2`.
  - mypy: `ignore_missing_imports` for `sentence_transformers`.
  - pytest: `addopts` gains `-m "not slow"`.
  - `.gitignore`: add `data/index/`.
  - CI: `setup-uv` with `enable-cache: true`.
  - Write `Embedder`, the settings, `FakeEmbedder`, and `make_fixtures.py`. Run the script once and commit its output.
- [ ] **Step 4: Run** all five checks. Expected: all pass.
- [ ] **Step 5: Commit** on `feat/stage3-setup`, then merge: `chore: add Stage 3 search dependencies, settings and test fakes`.

---

### Task 2 [Claude, You download and confirm]: The document library

**Files:**
- Create: `src/policy_qa/ingest/corpus.py`, `scripts/fetch_corpus.py`, `data/corpus/sources.csv`, `data/corpus/README.md`.
- Test: `tests/unit/ingest/test_corpus.py`.

**Interfaces, Produces:**
- `SourceEntry`, a frozen dataclass: `doc_id`, `title`, `year: int`, `publisher`, `format: Literal["pdf", "html"]`, `url`, `sha256`, `pages: int`, `fetched`.
- `load_sources(path: Path) -> list[SourceEntry]` raises `DataValidationError` for:
  - a missing file or column;
  - a repeated `doc_id`;
  - a `format` other than pdf or html;
  - a `sha256` that isn't 64 hex characters;
  - `pages < 1`.
- `scripts/fetch_corpus.py [--record]`:
  - Downloads any missing file into `raw_corpus_dir` (generic User-Agent, 60 s timeout).
  - With `--record`, fills in empty `sha256` and `pages`.
  - Without it, checks every file: the checksum matches, a PDF has text on at least half its pages, and the page count matches.
  - Prints one line per document and exits 1 on any problem.

- [ ] **Step 1:** Write the tests for `load_sources` first: `test_loads_fixture_sources`, plus one bad-input test per rule. **Run** them; expected FAIL. Then implement and run again; expected PASS.
- [ ] **Step 2 (Claude):** Search the official sites (§6.1 of the design) for the candidates:
  - the 2024, 2025 and 2026 budget speeches, as PDF or official web page;
  - the federal Citizens' Budget;
  - the 2026–2028 MTEF/FSP;
  - the Budget Call Circular;
  - if those fall short, the other explainers allowed in §2.

  Propose a list with URLs and add the rows to `sources.csv`, with `sha256` and `pages` empty.
- [ ] **Step 3 (You):**
  - Download each document in your browser into `data/raw/corpus/<doc_id>.pdf` (or `.html`: in the browser use "Save page as… → Web page, HTML only").
  - Open each one and confirm it is the right document and that you can select its text.
  - Tell Claude any that are wrong or missing.
- [ ] **Step 4 (Claude):**
  - Run `uv run python scripts/fetch_corpus.py --record`, then `uv run python scripts/fetch_corpus.py`. Expected: every document OK.
  - **Gate:** at least 4 documents and about 100 pages (design §6.1). Below that, stop and ask the owner.
  - Write `data/corpus/README.md`: what each document is, why it was chosen, and the gaps.
- [ ] **Step 5: Commit** on `feat/corpus`, then merge: `data: add the Stage 3 document library and its sources`.

---

### Task 3 [You]: Read a PDF page by page (`ingest/pdf_loader.py`)

**Files:** Create `src/policy_qa/ingest/pdf_loader.py`. Test `tests/unit/ingest/test_pdf_loader.py`.

**Interfaces, Produces:** `PdfLoader().load(path: Path) -> Document`:
- `doc_id = path.stem` and `source = str(path)`.
- `pages = tuple(Page(n, raw_text))` for every page, numbered from 1, including blank ones.
- `text = "\n\n".join(page.text for page in pages)`.
- Raises `DocumentLoadError` when:
  - the file is missing (`"not found"`);
  - it is not a readable PDF (`"could not read"`);
  - it is encrypted (`"encrypted"`);
  - fewer than half its pages have any non-space text (`"no extractable text (scanned?)"`).

- [ ] **Step 1 (Claude):** Create branch `feat/pdf-loader`, write the spec tests, and add a stub. The tests:

```python
def test_loads_every_page(sample_pdf_path):
    doc = PdfLoader().load(sample_pdf_path)
    assert doc.doc_id == "sample_report" and [p.number for p in doc.pages] == [1, 2, 3, 4]
    assert "schools and universities" in doc.pages[0].text
    assert doc.pages[1].text.strip() == ""            # Review Focus 3: blank page kept, numbering intact
    assert "Hospitals" in doc.pages[2].text
    assert doc.text == "\n\n".join(p.text for p in doc.pages)

def test_is_a_loader(): assert isinstance(PdfLoader(), Loader)
def test_missing_file(tmp_path): ...               # match="not found"
def test_not_a_pdf(tmp_path): ...                  # a .pdf holding "hello"; match="could not read"
def test_encrypted(encrypted_pdf_path): ...        # match="encrypted"
def test_scanned(image_only_pdf_path): ...         # match="no extractable text"
```

- [ ] **Step 2 (You):** Implement it with `pypdf.PdfReader` and `page.extract_text()`, until `uv run pytest tests/unit/ingest/test_pdf_loader.py -v` passes.
- [ ] **Step 3:** All five checks pass. Claude merges: `feat(ingest): load PDFs page by page`.

---

### Task 4 [You]: Remove running headers across the document (`clean_pages`)

**Files:** Modify `src/policy_qa/text/cleaning.py` (add the function; `clean_text` is unchanged). Test `tests/unit/text/test_clean_pages.py`.

**Interfaces:**
- Consumes: `clean_text`, `Document`, `Page`.
- Produces: `clean_pages(document: Document) -> Document`, with the same `doc_id`, `source`, `metadata` and page numbers:
  1. Find the running headers and footers: a stripped, non-blank line that appears on at least half of the pages **and** on at least 3 pages.
  2. Remove those lines from every page.
  3. Run `clean_text` on each page.
  4. Set `text = "\n\n".join(cleaned page texts)`.

- [ ] **Step 1 (Claude):** Create branch `feat/clean-pages`, write the spec tests, and add a stub. The tests build `Document`s directly:
  - `test_removes_a_header_on_most_pages`: 4 pages, where `Federal Budget Office` is on pages 1, 3 and 4 and page 2 is empty. The header is gone from every page, and all the other text remains.
  - `test_keeps_a_line_on_too_few_pages`: the same line on 2 of 4 pages stays.
  - `test_short_documents_keep_everything`: with 2 pages, nothing is removed by repetition.
  - `test_page_numbers_and_count_unchanged`.
  - `test_text_is_the_cleaned_pages_joined`.
  - `test_page_number_lines_removed`: `Page 3` goes, through `clean_text`.
  - `test_input_not_changed`.
- [ ] **Step 2 (You):** Implement until the tests pass. Hint: count each line **once per page** with a `set`, then use a `Counter` across the pages.
- [ ] **Step 3:** All five checks pass. Claude merges: `feat(text): remove running headers across a document's pages`.

---

### Task 5 [You]: Cut pages into passages (`text/chunking.py`)

**Files:** Create `src/policy_qa/text/chunking.py`. Test `tests/unit/text/test_chunking.py`.

**Interfaces:**
- Consumes: `split_sentences(text, doc_id) -> list[Chunk]` (Stage 1), and a cleaned `Document` (Task 4).
- Produces: `chunk_document(document: Document, *, max_words: int = 150, overlap_sentences: int = 1) -> list[Chunk]`:
  - **Per page, in order:**
    - split the page into sentences;
    - group consecutive sentences while the group's word count (`len(text.split())`) stays ≤ `max_words`;
    - a single sentence longer than `max_words` is a chunk on its own.
  - **Overlap:** the next chunk restarts with the last `overlap_sentences` sentences of the previous one, but only if that leaves at least one new sentence, so the loop always moves forward.
  - **Each chunk:**
    - `chunk_id = f"{doc_id}:p{page}:c{n}"`, where `n` counts from 0 within the page;
    - `page = page.number`;
    - offsets point into `document.text`, and `text = document.text[start:end]`.
  - A page with no text gives no chunks.
  - Raises `ValueError` if `max_words < 1` or `overlap_sentences < 0`.

- [ ] **Step 1 (Claude):** Create branch `feat/chunking`, write the spec tests, and add a stub. The tests:

```python
def test_every_chunk_is_on_one_page_and_traceable(doc):        # doc: pages of known sentences
    for c in chunk_document(doc, max_words=12):
        assert doc.text[c.start_char:c.end_char] == c.text
        assert c.text in doc.pages[c.page - 1].text             # never crosses a page

def test_groups_sentences_up_to_max_words(): ...                # 4 five-word sentences, max 10 -> 2+2 (overlap 0)
def test_overlap_repeats_the_last_sentence(): ...               # overlap 1 -> chunks [s0 s1], [s1 s2], [s2 s3]
def test_long_sentence_is_its_own_chunk(): ...
def test_blank_page_gives_no_chunks_and_ids_keep_page_numbers(): ...  # Review Focus 3: ids "d:p1:c0", "d:p3:c0"
def test_chunk_ids_count_within_each_page(): ...
def test_bad_settings_raise(): ...                              # max_words=0, overlap_sentences=-1
```

- [ ] **Step 2 (You):** Implement until the tests pass. Hint: work out each page's start offset in `document.text` first; every page after it starts `len(page.text) + 2` characters later.
- [ ] **Step 3:** All five checks pass. Claude merges: `feat(text): cut documents into page-bounded passages`.

---

### Task 6 [You]: The vector store (`retrieval/vector_store.py`)

**Files:** Create `src/policy_qa/retrieval/vector_store.py`. Test `tests/unit/retrieval/test_vector_store.py`.

**Interfaces, Produces:** `NumpyVectorStore`:
- `add(vectors: npt.NDArray[np.float32], ids: Sequence[str]) -> None`:
  - appends, building one `(n, dim)` matrix;
  - raises `ValueError` if `vectors` isn't 2-D, if `len(ids) != len(vectors)`, if the `dim` differs from earlier vectors, or if an id repeats.
- `search(query_vector, k: int) -> list[tuple[str, float]]`:
  - scores are the dot product of every stored row with the query;
  - returns the best `k`, high first, with ties in the order they were added;
  - an empty store gives `[]`;
  - `k < 1` raises `QueryError`.
- `__len__`.
- `save(directory: Path) -> None` writes `vectors.npy` and `ids.json`.
- `NumpyVectorStore.load(directory: Path) -> NumpyVectorStore` raises `DataValidationError` if either file is missing.

- [ ] **Step 1 (Claude):** Create branch `feat/vector-store`, write the spec tests, and add a stub. The tests use hand-made unit vectors, so every score can be worked out by hand: `[1,0]`, `[0,1]`, and `[0.6, 0.8]`. For example, querying `[1,0]` gives `[("a", 1.0), ("c", 0.6), ("b", 0.0)]`. The other tests:
  - `test_k_limits_results`, `test_ties_keep_insertion_order`, `test_empty_store`;
  - `test_k_below_one`;
  - one test per `ValueError` rule;
  - `test_save_and_load_round_trip` (in `tmp_path`), `test_load_missing`.
- [ ] **Step 2 (You):** Implement it with `np.vstack`, `matrix @ query` and `np.argsort(-scores, kind="stable")`.
- [ ] **Step 3:** All five checks pass. Claude merges: `feat(retrieval): add a NumPy vector store`.

---

### Task 7 [You]: Semantic search (`retrieval/semantic.py`)

**Files:** Create `src/policy_qa/retrieval/semantic.py`. Test `tests/unit/retrieval/test_semantic.py`.

**Interfaces:**
- Consumes: `Embedder`, `NumpyVectorStore`, `Chunk`, `SearchHit`, `tokenize` (Stage 1).
- Produces: `SemanticRetriever(embedder: Embedder)`, which satisfies `Retriever`:
  - `index(chunks)`: embeds every chunk's text, builds a new store, and replaces anything indexed before.
  - `search(query, k=5) -> list[SearchHit]`:
    - `score` is the similarity, and `explanation = f"similarity {score:.2f}"`;
    - raises `QueryError` if `k < 1` or if `tokenize(query)` is empty (Review Focus 4);
    - returns `[]` if nothing has been indexed.
  - `classmethod from_index(embedder, store: NumpyVectorStore, chunks: Sequence[Chunk]) -> SemanticRetriever`: rebuilds the retriever from a saved index.
  - `chunks` and `store` are read-only properties, used for saving.

- [ ] **Step 1 (Claude):** Create branch `feat/semantic`, write the spec tests with `FakeEmbedder`, and add a stub. The tests:
  - `test_is_a_retriever`;
  - `test_finds_the_passage_that_shares_words`: over the 3 fixture sentences, "hospitals equipment" ranks the page 3 passage first;
  - `test_explanation_shows_similarity`;
  - `test_index_replaces`, `test_k_limits`;
  - `test_empty_query_raises`: `"???"` and `"   "`;
  - `test_k_below_one_raises`, `test_nothing_indexed`;
  - `test_from_index_gives_same_results`.
- [ ] **Step 2 (You):** Implement until the tests pass.
- [ ] **Step 3:** All five checks pass. Claude merges: `feat(retrieval): add semantic search`.

---

### Task 8 [Claude]: The real embedding model and the web-page loader

**Files:**
- Create: `src/policy_qa/retrieval/embeddings.py`, `src/policy_qa/ingest/html_loader.py`.
- Test: `tests/unit/retrieval/test_embeddings.py`, `tests/unit/ingest/test_html_loader.py`.

**Interfaces, Produces:**
- `SentenceTransformerEmbedder(model_name: str)`:
  - loads the model on the first `embed` call, not before;
  - `embed` returns `float32` rows normalised to length 1 (`normalize_embeddings=True`).
- `HtmlLoader().load(path) -> Document`:
  - keeps the text of `h1`–`h6`, `p`, `li` and `blockquote`, outside `script`, `style`, `nav`, `header`, `footer` and `aside`;
  - joins the blocks with `"\n\n"` into a single `Page(1, …)`;
  - reads UTF-8 first, then cp1252;
  - raises `DocumentLoadError` for a missing file or a page with no text.

- [ ] **Step 1: Write the failing tests:**
  - `test_html_keeps_main_text`: the heading and both paragraphs are kept; `Home`, `var x` and `Copyright` are not;
  - `test_html_is_one_page`, `test_html_missing`, `test_html_no_text`;
  - `test_embedder_does_not_load_on_creation`: creating it with a model name that doesn't exist raises nothing;
  - `@pytest.mark.slow test_real_model_unit_vectors_and_similarity`: "money for schools" scores closer to "education allocation" than to "road construction".
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement** with `html.parser.HTMLParser`, and `sentence_transformers.SentenceTransformer` imported inside the first `embed` call.
- [ ] **Step 4: Run** `uv run pytest -v`, then `uv run pytest -m slow -v` locally. Expected: PASS. The slow run downloads the model once, about 90 MB.
- [ ] **Step 5: Commit** on `feat/embedder-html`, then merge: `feat: add the MiniLM embedder and an official web-page loader`.

---

### Task 9 [Claude]: Build and use the index: `policy-qa index` and `policy-qa find`

**Files:**
- Modify: `src/policy_qa/pipeline.py`, `src/policy_qa/cli.py`.
- Test: `tests/integration/test_index_cli.py`.

**Interfaces:**
- Consumes: everything from Tasks 1–8.
- Produces:
  - `pipeline.make_embedder(settings) -> Embedder`. Tests monkeypatch it to return `FakeEmbedder()`.
  - `pipeline.build_index(settings) -> IndexSummary(documents, pages, chunks)`:
    - for each source: load it (`PdfLoader` or `HtmlLoader` by `format`), `clean_pages`, `chunk_document(max_words, overlap_sentences)`;
    - index all the chunks semantically;
    - write `index_dir/{vectors.npy, ids.json, chunks.jsonl, manifest.json}`. The manifest holds `embedding_model`, the two chunk settings, and each `doc_id`'s `sha256`.
  - `pipeline.load_index(settings) -> LoadedIndex(chunks, semantic: SemanticRetriever, titles: dict[str, str], formats: dict[str, str])`:
    - raises `DataValidationError("no index yet: run policy-qa index")` if there is no index;
    - raises `DataValidationError("the index is out of date: run policy-qa index")` if the manifest doesn't match the settings and `sources.csv`.
  - `pipeline.find(question, k, backend: Literal["semantic", "keyword"], settings) -> list[SearchHit]`. `keyword` runs `KeywordRetriever` over the **same** chunks.
  - CLI:
    - `policy-qa index` prints `Indexed {documents} documents, {pages} pages, {chunks} passages`.
    - `policy-qa find QUESTION [--k 5] [--keyword]` prints `{rank}. ({score:.2f})  {title}, page {page}` (or `, web page`), then the ASCII passage, wrapped at 96 characters and indented 3 spaces, then a blank line.
    - No hits prints `No matches for: {question}`.

- [ ] **Step 1: Write the failing tests.** Each one copies `fixture_corpus_dir` into a `tmp_path` data dir and sets `POLICY_QA_DATA_DIR`:
  - `test_index_then_find`: "hospital equipment" puts `page 3` in result 1;
  - `test_find_keyword_backend`;
  - `test_find_web_page_shows_web_page`;
  - `test_find_before_index` (Review Focus 1);
  - `test_index_out_of_date_after_setting_change`, by setting `POLICY_QA_CHUNK_MAX_WORDS`, and `test_index_out_of_date_after_document_change`, by editing the `sha256` (Review Focus 2);
  - `test_find_empty_query_both_backends` and `test_find_k_zero` (Review Focus 4);
  - `test_find_output_is_ascii`: the `₦`/quote/dash passage gives `output.isascii()`, and `"N3.5 trillion"` appears (Review Focus 5);
  - `test_index_missing_document_file`: `Error:`, exit 1.
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement** the pipeline functions and the commands. The CLI catches only `PolicyQAError`, through `_fail`.
- [ ] **Step 4: Run** all five checks. Expected: all pass. Then run `uv run policy-qa index` on the real library locally: it reports the number of documents, pages and passages.
- [ ] **Step 5: Commit** on `feat/index-find`, then merge: `feat(cli): add policy-qa index and policy-qa find`.

---

### Task 10 [You, Claude validates]: The golden set

**Files:**
- Create: `data/eval/golden_qa.jsonl` (You), `src/policy_qa/evaluation/dataset.py` (Claude).
- Test: `tests/unit/evaluation/test_dataset.py`, `tests/integration/test_golden_set.py`.

**Interfaces, Produces:**
- `GoldenQuestion`, a frozen dataclass: `id`, `question`, `doc_id`, `pages: tuple[int, ...]`, `evidence`, `split: Literal["dev", "test"]`.
- `load_golden(path: Path, sources: Sequence[SourceEntry]) -> list[GoldenQuestion]` raises `DataValidationError`, naming the line number, for:
  - bad JSON or a missing field;
  - a repeated `id`;
  - an unknown `doc_id`;
  - an empty `pages`, or a page outside `1..sources[doc_id].pages`;
  - a `split` other than dev or test.

- [ ] **Step 1 (Claude):** Write the tests for `load_golden`, one per rule, and watch them fail. Then implement and watch them pass.
- [ ] **Step 2 (Claude):** Write `tests/integration/test_golden_set.py` against the **real** `data/eval/golden_qa.jsonl` and `data/corpus/sources.csv`. It checks:
  - the file loads;
  - there are ≥ 30 questions;
  - every document has ≥ 3;
  - about a third are `test` (from 30% to 40%).
- [ ] **Step 3 (You): write the questions by reading the documents, before using `find` on them.**
  - One JSON object per line:
    `{"id": "q01", "question": "...", "doc_id": "...", "pages": [4], "evidence": "a short quote from that page", "split": "dev"}`
  - At least a third of the questions use different words from the document, and some use its own words.
  - Every third question is `test`.
  - Claude checks that each `evidence` quote really appears on the listed page, but does not write the questions.
- [ ] **Step 4:** All five checks pass. Claude merges: `data: add the golden question set`.

---

### Task 11 [You, writing your own tests]: Scoring (`evaluation/metrics.py`)

**Files:** Create `src/policy_qa/evaluation/metrics.py`, `tests/unit/evaluation/test_metrics.py` (both yours).

**Interfaces, Produces:**
- `is_correct(hit: SearchHit, question: GoldenQuestion) -> bool`: `hit.chunk.doc_id == question.doc_id` **and** `hit.chunk.page in question.pages`.
- `first_correct_rank(hits: Sequence[SearchHit], question: GoldenQuestion) -> int | None`: the 1-based rank of the first hit that `is_correct`, or `None`.
- `recall_at_k(ranks: Sequence[int | None], k: int) -> float`: the share of ranks that are not `None` and are ≤ `k`.
- `reciprocal_rank(rank: int | None, cutoff: int = 10) -> float`: `1 / rank`, or `0.0` when the rank is `None` or above `cutoff`.
- `mrr(ranks: Sequence[int | None], cutoff: int = 10) -> float`: the mean of `reciprocal_rank`.
- Empty `ranks` raises `QueryError("no questions to score")`.

- [ ] **Step 1 (Claude):** Create branch `feat/metrics` and add a stub. Give the owner the list of cases to test:
  - the right page at rank 1, and at rank 3;
  - the right document with the wrong page (counts as **wrong**);
  - the wrong document with the right page (also wrong);
  - a question that accepts 2 pages;
  - no hits;
  - recall with ranks `[1, 3, None, 6]` and `k=5` → `0.5`;
  - MRR of `[1, 2, None, 20]` → `(1 + 0.5 + 0 + 0) / 4 = 0.375`;
  - the empty-list error.
- [ ] **Step 2 (You):** Write those tests, run them, and watch them fail.
- [ ] **Step 3 (You):** Implement until they pass.
- [ ] **Step 4:** All five checks pass. Claude merges: `feat(evaluation): add recall@k and MRR`.

---

### Task 12 [Claude, You decide]: `policy-qa eval`, the baseline, one experiment and the final score

**Files:**
- Create: `src/policy_qa/evaluation/run_eval.py`, `docs/eval/stage-3-part-1.md`.
- Modify: `src/policy_qa/cli.py`.
- Test: `tests/unit/evaluation/test_run_eval.py`, `tests/integration/test_eval_cli.py`.

**Interfaces, Produces:**
- `run_eval(retriever: Retriever, questions: Sequence[GoldenQuestion], *, name: str) -> EvalReport(name, questions, recall_at_5, mrr, misses: list[Miss(question, top_hits)])`. It searches with `k=10`.
- `policy-qa eval [--retriever keyword|semantic|both] [--split dev|test] [--details]`:
  - The defaults are `both` and `dev`.
  - It prints the header `Retriever   Questions  recall@5    MRR`, then one row per retriever, with the metrics to 2 decimals.
  - `--details` adds, for each miss: `MISS {id}: {question}`, then `  expected {doc_id} p{pages}; got {doc_id}:p{page}, ...`, listing the top 3 hits.

- [ ] **Step 1: Write the failing tests:**
  - `run_eval` with `FakeEmbedder` on the fixture corpus and `golden_sample.jsonl`: the `dev` split gives 3 questions, and recall and MRR are between 0 and 1;
  - a retriever that always returns the right page scores `1.0` and `1.0`;
  - the CLI header and rows;
  - `--details` lists a miss;
  - `--split test` gives 1 question;
  - a bad `--split` gives `Error:`, exit 1;
  - running before `index` gives the Review Focus 1 message.
- [ ] **Step 2: Run** them. Expected: FAIL. Then **Step 3: Implement**, and **Step 4:** all five checks pass. Merge `feat(cli): add policy-qa eval`.
- [ ] **Step 5 (Claude): Baseline.** Run `uv run policy-qa eval` on the real index (`dev` split). Record both rows, the date and the settings in `docs/eval/stage-3-part-1.md`, and set the targets with the owner.
- [ ] **Step 6 (You decide): One experiment.**
  - Change **one** setting, for example `POLICY_QA_CHUNK_MAX_WORDS=80`, then `250`.
  - Re-run `index` and `eval` each time, and record each result.
  - The owner picks the setting to keep, from the **dev** numbers only.
  - Claude makes it the default in `config.py` if it changed.
- [ ] **Step 7 (Claude): The final score.** Run `uv run policy-qa eval --split test` **once**, with the chosen setting, and record it with one sentence comparing it with dev.
- [ ] **Step 8: Commit** on `docs/eval-baseline`, then merge: `docs: record the Stage 3 part 1 evaluation`.

---

### Task 13 [You, Claude assists]: Wrap-up

- [ ] **Step 1 (Claude):**
  - README: add a "Stage 3 part 1 demo" section with real `find` output (one paraphrased question, semantic vs `--keyword`) and the eval table.
  - Update the stage table, the "How it works" diagram, the module table and the test count.
- [ ] **Step 2 (You):** Write `docs/learning-notes/stage-3-part-1.md` in your own words: what each part does; the ideas you learned (vectors, normalising, the dot product, recall@k and MRR, why some questions are kept back); what was hardest; what the scores taught you; one thing you'd do differently.
- [ ] **Step 3:** All five checks pass on main and the CI badge is green. Then `git tag stage-3-part-1` and push the tag.
