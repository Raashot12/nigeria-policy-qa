# Policy & Budget Q&A Assistant — Architecture Design

**Date:** 2026-12-01 · **Status:** Draft for approval · **Source:** *Piecemeal Python & ML Project Blueprint*

---

## 1. Intent — what and why

Build a **Public Policy & Budget Q&A Assistant**: a tool that reads Nigerian policy documents and budget data and answers questions about them *with sources*.

The project has two purposes, in this order:

1. **Learning vehicle.** The owner is transitioning into machine learning and learns Python and ML by building this one project in four stages (text processing → pandas → semantic search/RAG → web app). Every concept learned must solve a real problem in the build.
2. **Portfolio piece.** The final app is deployed publicly (Hugging Face Spaces) and linked from a CV and LinkedIn, so the codebase itself will be read by reviewers and must look like professional engineering work.

The owner requires the implementation to be **modular, readable, explainable, verifiable and testable**.

## 2. Goals, non-goals, anti-goals

**Goals**
- One codebase that evolves through four stages without rewrites.
- Every module has a single job, a typed interface, and its own tests.
- Every answer the system gives is traceable to a source (document, page, sentence).
- ML quality is *measured* (retrieval and answer evaluation), not eyeballed.
- A live public demo by Stage 4.

**Non-goals**
- Production scale, multi-user accounts, authentication.
- Training or fine-tuning models.
- OCR of scanned/image-only PDFs (text-based PDFs only; revisit later if needed).
- Live data feeds; data is loaded from files.

**Anti-goals** (would count as failure even if it "works")
- An answer shown without a citation, or a citation that doesn't support the answer.
- Code the owner cannot explain line by line.
- Notebooks as the source of truth for logic.
- Frameworks that hide the mechanics *before they are learned*. RAG is built by hand first so every step is visible. LangChain is added only afterwards, as a comparison (Stage 3b).

## 3. Constraints

- Windows 11, Python 3.12, `uv` and `git` already installed.
- Free tiers only by default. Hugging Face Spaces free hardware is **CPU-only**, which limits running large language models inside the deployed app.
- Timeline follows the blueprint: Stage 1 weeks 1–3, Stage 2 weeks 4–8, Stage 3 months 3–5, Stage 4 month 6+.
- Nigerian budget documents are often PDFs with messy tables; ingestion must tolerate imperfect text.

## 4. Approaches considered

| Approach | Trade-off | Verdict |
|---|---|---|
| **A. One package, swappable parts** — a single `policy_qa` package; each stage adds new implementations behind stable interfaces | Slightly more up-front structure; introduces interfaces early | **Chosen** by the owner. Professional, testable in isolation, the four stages become one evolving app |
| B. One folder per stage | Simplest start, but code gets copied forward and Stage 4 must stitch four codebases | Rejected |
| C. Notebooks first, package later | Matches a Colab start, but hard to test and the later refactor is painful | Rejected: conflicts with "testable and verifiable" |

## 5. Working agreement (decided by the owner: "mixed")

| Claude writes (plumbing) | Owner writes (core logic) |
|---|---|
| Project setup, `pyproject.toml`, tooling, CI | Text cleaning, sentence splitting, word stats |
| Config, logging, CLI wiring | Keyword retriever |
| Core data types and interfaces (explained) | Budget analysis functions and charts |
| Test fixtures and *spec tests* for Stage 1 | Chunking, embeddings use, vector search |
| Streamlit app shell, Docker, deployment | Prompt building, answer + citation logic |
| Evaluation harness skeleton | Evaluation metrics and golden Q&A set |

**Tests as the spec (Claude's call):** in Stage 1, Claude writes failing tests that describe each function, and the owner implements until they pass. The owner writes a growing share of the tests from Stage 2 on, and most of them in Stages 3–4. This teaches testing gradually, and "done" is always objectively checkable.

## 6. Architecture

### 6.1 Layers and the dependency rule

```mermaid
flowchart TB
    subgraph Interfaces["Entry points"]
        CLI[cli.py] 
        APP[app/streamlit_app.py]
    end
    PIPE[pipeline.py<br/>QAPipeline]
    subgraph Components["Components (swappable)"]
        ING[ingest/]
        TXT[text/]
        ANA[analysis/]
        RET[retrieval/]
        GEN[generation/]
        EVAL[evaluation/]
    end
    CORE[core/<br/>models · interfaces · exceptions]
    CLI --> PIPE
    APP --> PIPE
    CLI --> ANA
    PIPE --> ING & TXT & RET & GEN
    EVAL --> PIPE
    ING & TXT & ANA & RET & GEN --> CORE
```

**Dependency rule:** arrows point downward only. `core/` imports nothing from the project. Components never import `pipeline`, `cli` or `app`. This rule is **enforced automatically** in CI with `import-linter`, so it cannot silently decay.

### 6.2 Core data types (`core/models.py`)

Plain frozen `dataclasses`, so they're easy to read, immutable and easy to test.

| Type | Fields (essential) | Purpose |
|---|---|---|
| `Document` | `doc_id`, `source` (path/URL), `text`, `pages: list[Page]`, `metadata` | A loaded file |
| `Page` | `number`, `text` | Keeps page numbers for citations |
| `Chunk` | `chunk_id`, `doc_id`, `text`, `page`, `start_char`, `end_char` | Unit of retrieval (a sentence in Stage 1, a passage in Stage 3) |
| `SearchHit` | `chunk`, `score`, `explanation` | A result, *with why it matched* (matched terms or similarity) |
| `Citation` | `doc_id`, `page`, `quote` | Evidence behind an answer |
| `Answer` | `question`, `text`, `citations`, `hits` | Final output; always carries its evidence |

### 6.3 Interfaces (`core/interfaces.py`)

`typing.Protocol` classes: any object with the right methods fits, with no inheritance needed.

```python
class Loader(Protocol):
    def load(self, path: Path) -> Document: ...

class Retriever(Protocol):
    def index(self, chunks: Sequence[Chunk]) -> None: ...
    def search(self, query: str, k: int = 5) -> list[SearchHit]: ...

class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> np.ndarray: ...   # shape (n, dim), L2-normalised

class LLMClient(Protocol):
    def generate(self, prompt: str, *, max_tokens: int) -> str: ...
```

**Why this matters:** `KeywordRetriever` (Stage 1) and `SemanticRetriever` (Stage 3) both satisfy `Retriever`, so the pipeline, CLI and app never change when search gets smarter. Tests use fakes (`FakeEmbedder`, `FakeLLM`) that satisfy the same protocols, which makes them fast and deterministic.

### 6.4 The pipeline (`pipeline.py`)

```
question ─► Retriever.search(k) ─► [SearchHit…] ─► prompts.build(question, hits)
        ─► LLMClient.generate ─► answer.parse_citations ─► Answer(text, citations, hits)
```
- In Stages 1–2 there is no LLM: the "answer" is the ranked list of matching sentences, which is already cited by construction.
- In Stage 3, `QAPipeline(retriever, llm)` adds generation. If no retrieved passage scores above a threshold, the pipeline returns **"Not found in the provided documents"** instead of letting the LLM guess (this enforces the anti-goal).

### 6.5 Scope boundaries between stages (Claude's calls)

- **Tables vs Q&A:** Stage 2's budget tables are an analysis feature (notebook + `policy-qa budget` CLI). They are **not** wired into the Q&A pipeline in v1; Q&A answers from document text. Answering numeric questions directly from tables (e.g. text-to-pandas) is a possible v2, not part of this plan.
- **Corpus in the app:** the deployed app ships with a small pre-indexed corpus of public Nigerian budget documents (index files built offline by `policy-qa index`). A user-uploaded PDF is indexed in memory for that session only and is never stored.

## 7. Folder structure

```
MLGovProject/
├── pyproject.toml            # deps, tool config (ruff, mypy, pytest, import-linter)
├── uv.lock                   # exact, reproducible dependency versions
├── README.md                 # what it is, quickstart, architecture link, demo link
├── .gitignore  .env.example  .pre-commit-config.yaml
├── .github/workflows/ci.yml  # lint → type-check → import rules → tests on every push
│
├── docs/
│   ├── design/               # this document
│   ├── decisions/            # ADRs: one short file per significant decision
│   └── learning-notes/       # owner's own notes per stage (explainability)
│
├── data/
│   ├── README.md             # every dataset: source URL, date fetched, licence
│   ├── raw/                  # original downloads (git-ignored)
│   ├── processed/            # cleaned outputs (git-ignored)
│   └── eval/golden_qa.jsonl  # hand-written test questions + expected sources (committed)
│
├── notebooks/                # exploration & Stage 2 analysis; imports from policy_qa
│
├── src/policy_qa/
│   ├── __init__.py
│   ├── config.py             # settings from env/.env (pydantic-settings)
│   ├── logging_setup.py      # one place to configure logging
│   ├── cli.py                # `policy-qa search | stats | budget | ask | eval`
│   ├── pipeline.py           # QAPipeline: wires retriever + LLM
│   ├── core/
│   │   ├── models.py         # Document, Page, Chunk, SearchHit, Citation, Answer
│   │   ├── interfaces.py     # Loader, Retriever, Embedder, LLMClient protocols
│   │   └── exceptions.py     # PolicyQAError and subclasses
│   ├── ingest/
│   │   ├── text_loader.py    # S1  .txt → Document
│   │   ├── tabular.py        # S2  CSV/JSON → validated DataFrame
│   │   └── pdf_loader.py     # S3  .pdf → Document with pages (pypdf)
│   ├── text/
│   │   ├── cleaning.py       # S1  normalise whitespace, strip artefacts
│   │   ├── sentences.py      # S1  split into sentences (with char offsets)
│   │   ├── stats.py          # S1  word frequencies, stopwords
│   │   └── chunking.py       # S3  overlapping passages that keep page numbers
│   ├── analysis/
│   │   ├── budget.py         # S2  filter by ministry, % change, top-N
│   │   └── plots.py          # S2  charts; functions return Figure objects
│   ├── retrieval/
│   │   ├── keyword.py        # S1  KeywordRetriever
│   │   ├── embeddings.py     # S3  SentenceTransformerEmbedder
│   │   ├── vector_store.py   # S3  in-memory NumPy cosine search (+ save/load)
│   │   └── semantic.py       # S3  SemanticRetriever = Embedder + VectorStore
│   ├── generation/
│   │   ├── prompts.py        # S3  numbered-source prompt template
│   │   ├── llm.py            # S3  LLMClient implementations + FakeLLM
│   │   └── answer.py         # S3  parse [n] citations, validate against hits
│   ├── integrations/
│   │   └── langchain/        # S3b optional adapters (Retriever, LLMClient) for comparison
│   ├── evaluation/
│   │   ├── dataset.py        # S3  load golden_qa.jsonl
│   │   ├── metrics.py        # S3  recall@k, MRR, citation accuracy
│   │   └── run_eval.py       # S3  produce a metrics report
│   └── app/
│       └── streamlit_app.py  # S4  thin UI over QAPipeline
│
├── tests/
│   ├── conftest.py           # shared fixtures (sample docs, fakes)
│   ├── fixtures/             # tiny sample .txt / .csv / .pdf files
│   ├── unit/                 # mirrors src/policy_qa/ one-to-one
│   └── integration/          # pipeline end-to-end with fakes; slow real-model tests
│
└── deploy/
    ├── Dockerfile            # S4  image for Hugging Face Spaces (Docker Space)
    └── space-README.md       # S4  Spaces metadata header
```

## 8. Stage-by-stage build

Each stage ends with a **Definition of Done**: all checks green in CI, a working demo command, the owner's learning note written, and a git tag (`stage-1`, …).

### Stage 1 — Text Cleaner (weeks 1–3)
- **Owner builds:** `text/cleaning.py`, `text/sentences.py`, `text/stats.py`, `retrieval/keyword.py`, `ingest/text_loader.py`.
- **Claude builds:** project setup, CI, `core/`, CLI commands `policy-qa stats <file>` and `policy-qa search <file> <keyword…>`, spec tests.
- **Demo:** `policy-qa search data/raw/budget_speech_2026.txt inflation subsidy` prints each matching sentence with its position and matched terms.
- **Data:** a Nigerian federal budget speech saved as plain text.

### Stage 2 — Pandas Explorer (weeks 4–8)
- **Owner builds:** `ingest/tabular.py` (with explicit column/type checks), `analysis/budget.py`, `analysis/plots.py`, an analysis notebook that *imports* these functions.
- **Claude builds:** CLI `policy-qa budget top --year 2026 --n 10`, test fixtures (small synthetic budget CSV with known answers).
- **Demo:** notebook on GitHub showing allocations by ministry, year-on-year % change and a top-10 bar chart.
- **Data:** Nigerian federal budget allocations by ministry (Budget Office of the Federation / Appropriation Acts; BudgIT and World Bank indicators as alternatives). Exact source recorded in `data/README.md`.

### Stage 3 — Semantic Search & RAG (months 3–5)
- **Owner builds:** `ingest/pdf_loader.py`, `text/chunking.py`, `retrieval/semantic.py` + `vector_store.py`, `generation/*`, `evaluation/metrics.py`, a golden set of **≥ 30** questions with expected source pages.
- **Claude builds:** embedder wrapper, LLM client wrappers, `FakeLLM`/`FakeEmbedder`, eval runner, CLI `policy-qa ask` and `policy-qa eval`.
- **Default model choices (Claude's call, swappable by config):** embeddings `sentence-transformers/all-MiniLM-L6-v2` (small, CPU-friendly); vector store = NumPy cosine similarity (transparent; swap to FAISS only if the corpus outgrows it).
- **Verification:** `policy-qa eval` reports recall@5, MRR and citation accuracy. Targets are set after a first baseline run, and each change to chunking/retrieval is judged against that baseline.
- **Demo:** ask "How much is going to hospitals?" and get an answer citing the pages on healthcare infrastructure.

### Stage 3b — LangChain comparison (end of Stage 3, decided by the owner)
- **Why:** LangChain appears in many ML/LLM job postings. Building it *after* the hand-made pipeline means the owner understands what it automates, and the comparison is measured, not anecdotal.
- **What:** a new optional subpackage `src/policy_qa/integrations/langchain/` with adapters that satisfy the existing interfaces: `LangChainRetriever` (a `Retriever` built on LangChain's text splitter + vector store, using the same embedding model) and, optionally, `LangChainLLMClient` (an `LLMClient`). Pipeline, CLI and app are unchanged; the backend is chosen by config (`RETRIEVER_BACKEND=handmade|langchain`).
- **Isolation:** LangChain is an *optional dependency group* (`uv sync --extra langchain`). Core code never imports it; an import-linter contract enforces that only `integrations/langchain/` may. Its tests are skipped when the extra isn't installed.
- **Owner builds:** the adapters and a comparison write-up. **Claude builds:** the config switch, the dependency group, and `policy-qa eval --backend both`, which runs the golden set against both and prints a side-by-side table (recall@5, MRR, citation accuracy, latency).
- **Done when:** both backends pass the same eval; `docs/decisions/ADR-00x-langchain-comparison.md` records the results and which backend the deployed app uses, and why.

### Stage 4 — Web App & Deployment (month 6+)
- **Owner builds:** UI decisions (what is shown, how citations display), the user-facing copy, the README write-up.
- **Claude builds:** Streamlit app shell over `QAPipeline`, Dockerfile, Spaces config, secrets handling.
- **Demo:** public URL. Upload a PDF, ask a question, get an answer with clickable sources.

## 9. Quality system — how "verifiable and testable" is enforced

| Concern | Mechanism |
|---|---|
| Formatting & lint | `ruff format` + `ruff check` (pre-commit and CI) |
| Types | Type hints everywhere; `mypy` with `disallow_untyped_defs` on `src/` (strict mode on `core/` only, so beginner code isn't buried in errors) |
| Architecture rules | `import-linter` contracts from §6.1 |
| Unit tests | `pytest`; one test file per module; tiny fixtures; no network |
| ML tests | Fakes for unit tests; real-model tests marked `@pytest.mark.slow` (run on demand) |
| Coverage | `pytest-cov`; target ≥ 85 % on `core/`, `text/`, `retrieval/`, `generation/` |
| ML quality | Golden Q&A set + `policy-qa eval` metrics report (Stage 3+) |
| Reproducibility | `uv.lock`, fixed random seeds, data sources logged in `data/README.md` |
| CI | GitHub Actions: lint → types → import rules → tests on every push |

## 10. Explainability — making the code and the system understandable

- **Code:** every public function has a docstring that explains *why*, not just *what*, plus a runnable example (`doctest`) where useful.
- **Results:** every `SearchHit` carries an `explanation` (matched terms in Stage 1, similarity score in Stage 3). Every `Answer` carries citations that are validated against what was actually retrieved.
- **Decisions:** ADRs in `docs/decisions/` record choices and their reasons (first: *ADR-001 one package with swappable parts*).
- **Learning:** the owner writes `docs/learning-notes/stage-N.md` at the end of each stage: what was learned and what was hard. These double as interview material.

## 11. Git workflow (Claude's call)

- Public GitHub repo, `main` always green.
- One short-lived branch per task (`feat/sentence-splitter`), merged when CI passes.
- Conventional commit messages (`feat:`, `fix:`, `test:`, `docs:`).
- Tag at the end of each stage so the project's evolution is visible to reviewers.

## 12. Decided vs left open

**Decided by the owner:** the four-stage roadmap (blueprint); architecture approach A; the mixed working split; a LangChain comparison at the end of Stage 3 (Stage 3b).

**Claude's calls (correct any of them):** `uv` + `src/` layout; frozen dataclasses for data types; `Protocol` interfaces; Typer for the CLI; pydantic-settings for config; ruff, mypy, pytest, import-linter, pre-commit, GitHub Actions; RAG hand-built first, LangChain kept to an optional, isolated adapter; tests-as-spec in Stage 1; NumPy vector store; MiniLM embeddings; Docker Space for deployment; tables kept out of Q&A in v1; app ships a pre-indexed corpus plus session-only uploads; mypy strict only on `core/`; VS Code locally rather than Colab (Colab stays fine for quick experiments).

**Deferred to the start of Stage 3:** which LLM backs `LLMClient`. Options are (a) a hosted API such as Claude (best answer quality, small per-use cost, simplest on CPU-only hosting), (b) the Hugging Face Inference API (free tier with rate limits), or (c) a small local model (free, but slow on CPU). The interface makes this a config change, not a rewrite.

**Left to the builder:** exact chunk size/overlap (tuned via eval), stopword list, chart styling, minor library versions.
