# Stage 3b (LangChain comparison) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Ownership:**
> - Every task is **[Claude]**: the owner asked Claude to write the code and explain it.
> - Steps marked **(You decide)** are the owner's: paid runs and the Stage 4 backend.

**Goal:** A native LangChain search-and-answer chain over the same library, switched on with `POLICY_QA_BACKEND=langchain`, held to the same checks, measured against the hand-built pipeline, and recorded in ADR-002.

**Architecture:**
- **The LangChain code** lives only in `src/policy_qa/integrations/langchain/`:
  - `index.py` covers loading, per-page splitting, `InMemoryVectorStore` and its saved index;
  - `retriever.py` holds the `EnsembleRetriever` adapter;
  - `chain.py` holds the LCEL chain and `ask_langchain`.
- **`pipeline`** reaches it only through a dynamic import, and import-linter forbids `langchain*` everywhere else.
- **Our `check_answer`, prompt rules and evaluations** are reused unchanged.

**Tech Stack:** langchain-core 1.9, langchain-community 0.4 (+ rank-bm25), langchain-classic 1.1, langchain-anthropic 1.9, langchain-huggingface 1.3, langchain-text-splitters 1.2, as the optional extra `langchain`. Plus the existing stack.

**Spec:** `docs/design/2026-12-30-stage-3b-langchain-design.md`

## Global Constraints

- **Everything in the earlier Global Constraints holds:**
  - the five checks;
  - a branch per task;
  - ASCII output;
  - one `Error:` line, never a traceback;
  - no real model calls in tests;
  - every paid run is approved.
- **Only `policy_qa.integrations.langchain` may import `langchain*`** (an import-linter `forbidden` contract). Without the extra, the whole project still installs, `mypy src` passes (with `ignore_missing_imports` for `langchain*`), and LangChain tests are skipped via `pytest.importorskip`.
- **Settings:**
  - `backend: Literal["handmade", "langchain"] = "handmade"`;
  - LangChain index files live in `data/index/langchain/` (`store.json`, `manifest.json`), and the manifest holds the model, `chunk_size` 500, `chunk_overlap` 100 and each document's sha256.
- **The same as the hand-built pipeline:**
  - MiniLM, normalised;
  - `RULES` from `generation.prompts`;
  - source labels `[n] <title>, page <p>` (or `, web page`);
  - 20 passages;
  - the threshold 0.47 on the **best vector similarity**;
  - `check_answer`;
  - `max_tokens` 4000;
  - `llm_model` and `llm_effort`.
- **Page numbers:** `PyPDFLoader`'s 0-based `page` + 1. The two web pages come from our `HtmlLoader` as page 1.
- **Errors:**
  - `Error: LangChain isn't installed: run uv sync --extra langchain`;
  - `Error: no LangChain index yet: run policy-qa index --langchain`;
  - `Error: the LangChain index is out of date: run policy-qa index --langchain`.

## Review Focus

1. **`POLICY_QA_BACKEND=langchain` without the extra installed** must give the "isn't installed" error for `ask`, `find`, `eval` and `index --langchain`, while the hand-built pipeline keeps working. → test in Task 5.
2. **A LangChain index that's missing, or out of date** (a document's checksum or a splitter setting changed) must give the one-line error, never stale results. → test in Task 2.
3. **A blank page in the middle of a PDF** must not shift the page numbers of later passages (`sample_report.pdf` page 2). → test in Task 2.
4. **ChatAnthropic stopping at `max_tokens`, refusing, or failing to sign in** must give the same one-line `LLMError`s as `ClaudeClient`. → test in Task 4.
5. **A question with no words, with the LangChain backend,** must give `Error:` before any search or model call. → test in Task 5.

---

### Task 1 [Claude]: The extra, the isolation rule, the setting, and a probe of `langchain-anthropic`

**Files:**
- Modify: `pyproject.toml`, `uv.lock`, `.github/workflows/ci.yml`, `src/policy_qa/config.py`, `.env.example`.
- Create: `src/policy_qa/integrations/langchain/__init__.py`, `docs/eval/langchain-comparison.md` (with the probe notes).
- Test: `tests/unit/test_config.py`.

- [ ] **Step 1: Write the failing tests:**
  - `test_backend_default_and_choices` (default `handmade`; `fuzzy` rejected);
  - `test_backend_does_not_touch_the_manifest`.
- [ ] **Step 2: Run** them. Expected: FAIL. **Step 3: Implement:**
  - `uv add --optional langchain langchain-core langchain-community langchain-classic langchain-anthropic langchain-huggingface langchain-text-splitters rank-bm25`;
  - the import-linter contract `forbidden` from `policy_qa` (all modules except `policy_qa.integrations.langchain`) to `langchain*`;
  - the mypy override;
  - CI runs `uv sync --locked --extra langchain`;
  - the setting.
- [ ] **Step 4: Probe (free, no network):**
  - check against the **installed** `langchain-anthropic` that `ChatAnthropic(model=...)` without an API key leaves key resolution to the SDK, so `ant auth login` works;
  - find how its request payload carries `output_config={"effort": ...}` and `betas`/`fallbacks` (fields or `model_kwargs`), by building the payload with `_get_request_payload` and no network;
  - record the findings in `docs/eval/langchain-comparison.md` §0.
- [ ] **Step 5:** all five checks pass, with and without the extra (`uv sync` / `uv sync --extra langchain`). Commit on `feat/langchain-setup`, then merge.

---

### Task 2 [Claude]: The LangChain index (`integrations/langchain/index.py`)

**Files:** Create `src/policy_qa/integrations/langchain/index.py`. Modify `src/policy_qa/cli.py` (`index --langchain`). Test `tests/unit/integrations/test_langchain_index.py`.

**Interfaces, Produces:**
- `load_documents(settings) -> list[langchain_core.documents.Document]`:
  - one Document per PDF page or web page;
  - metadata: `doc_id`, `page` (1-based), `title`, `format`.
- `split_documents(docs) -> list[Document]`:
  - a `RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)` per page;
  - adds `chunk_id = f"{doc_id}:p{page}:lc{n}"`.
- `build_langchain_index(settings, embeddings) -> IndexSummary`: dumps the store and writes the manifest last.
- `load_langchain_index(settings, embeddings) -> InMemoryVectorStore`, with the two errors from Global Constraints. Checksums come from `sources.csv` and the files on disk, mirroring part 1's checks, without importing `pipeline`.
- `make_embeddings(settings)` returns `HuggingFaceEmbeddings(model_name=..., encode_kwargs={"normalize_embeddings": True})`. Tests use `FakeLangChainEmbeddings` (in `tests/fakes.py`), which wraps `FakeEmbedder` as a LangChain `Embeddings`.

- [ ] **Step 1: Write the failing tests** on the fixture library. The file starts with `pytest.importorskip("langchain_core")`.
  - `test_pdf_pages_are_one_based_and_blank_page_kept_out_of_chunks` (Review Focus 3: chunks on pages 1, 3, 4 only);
  - `test_web_page_is_one_document_on_page_1`;
  - `test_chunks_are_at_most_500_chars_and_keep_their_page`;
  - `test_build_then_load_round_trip`;
  - `test_no_index_yet`;
  - `test_out_of_date_after_file_change` and `test_out_of_date_after_setting_change` (Review Focus 2);
  - `test_cli_index_langchain_reports_documents_pages_passages`.
- [ ] **Step 2: Run** them. Expected: FAIL. **Step 3: Implement**, then **Step 4:** the five checks pass. Commit on `feat/langchain-index`, then merge.

---

### Task 3 [Claude]: The LangChain hybrid retriever, and recall@20

**Files:**
- Create: `src/policy_qa/integrations/langchain/retriever.py`.
- Modify: `src/policy_qa/pipeline.py` (`retriever_for` gains `"langchain"` by dynamic import), `src/policy_qa/evaluation/run_eval.py`, `src/policy_qa/cli.py`.
- Test: `tests/unit/integrations/test_langchain_retriever.py`, `tests/unit/evaluation/test_run_eval.py`, `tests/integration/test_eval_cli.py`.

**Interfaces, Produces:**
- `LangChainRetriever(store, docs)`, which satisfies our `Retriever`:
  - `search(query, k)` uses `EnsembleRetriever([store.as_retriever(search_kwargs={"k": 100}), BM25Retriever.from_documents(docs, k=100)], weights=[0.5, 0.5])`;
  - it returns `SearchHit`s whose `Chunk`s are rebuilt from metadata, with `score = 1/rank` and `explanation = "langchain ensemble #<rank>"`;
  - `QueryError` comes for no words or `k < 1`.
- `pipeline.retriever_for(index, "langchain")`.
- `EvalReport.recall_at_20`: `run_eval` fetches 20 results per question, and the `eval` table gains a `recall@20` column.
- `eval --retriever langchain`, with `all` now including it when the extra is installed.

- [ ] **Step 1: Write the failing tests:**
  - `test_is_a_retriever`;
  - `test_ensemble_returns_our_hits_with_pages`;
  - `test_query_without_words_raises`;
  - `test_recall_at_20_reported`, plus the table header with `recall@20`;
  - `test_eval_retriever_langchain_row`, which skips without the extra.
- [ ] **Step 2: Run** them. Expected: FAIL. **Step 3: Implement**, then **Step 4:** the checks pass. Commit on `feat/langchain-retriever`, then merge.

---

### Task 4 [Claude]: The LCEL chain (`integrations/langchain/chain.py`)

**Files:**
- Create: `src/policy_qa/integrations/langchain/chain.py`.
- Modify: `src/policy_qa/generation/llm.py` (extract `translate_api_error(error, model) -> LLMError` and `check_stop_reason(stop_reason)`, used by both clients).
- Test: `tests/unit/integrations/test_langchain_chain.py`, `tests/unit/generation/test_llm.py`.

**Interfaces, Produces:**
- `build_chain(chat_model)`, an LCEL `Runnable` taking `{"question", "sources"}`:
  - `ChatPromptTemplate` (with `RULES`, the numbered sources, then the question) `| chat_model | stop-reason check | StrOutputParser()`.
- `format_sources(hits, titles, formats) -> str`, which gives the same text as `build_prompt`'s sources part.
- `make_chat_model(settings)` gives `ChatAnthropic(model=settings.llm_model, max_tokens=4000, ...)`, with effort and the fallback passed as Task 1's probe found.
- `ask_langchain(question, settings, *, chat_model=None) -> Answer`:
  1. load the LangChain index;
  2. if the best vector similarity (k = 1) is below the threshold, return `not_found` with no call;
  3. otherwise take the `LangChainRetriever` top 20, `build_chain(...).invoke`, then `check_answer(..., titles=...)`.

  SDK errors become `translate_api_error`.

- [ ] **Step 1: Write the failing tests.** They use LangChain's `GenericFakeChatModel` (or a small `BaseChatModel` stand-in that sets `response_metadata["stop_reason"]`).
  - `test_prompt_matches_handmade_rules_and_labels`;
  - `test_answered_goes_through_our_checks`, including an unsupported figure coming back `unverified`;
  - `test_below_threshold_is_not_found_without_a_call`;
  - `test_cut_off_and_refusal_raise_llm_error`, `test_sign_in_error_is_one_line` (Review Focus 4);
  - the existing `ClaudeClient` tests still pass after the helper extraction.
- [ ] **Step 2: Run** them. Expected: FAIL. **Step 3: Implement**, then **Step 4:** the checks pass. Commit on `feat/langchain-chain`, then merge.

---

### Task 5 [Claude]: The backend switch for `ask`, `find`, `eval --answers` and `index`

**Files:**
- Modify: `src/policy_qa/pipeline.py`, `src/policy_qa/evaluation/answers.py`, `src/policy_qa/cli.py`.
- Test: `tests/integration/test_langchain_backend_cli.py`.

**Interfaces, Produces:**
- `pipeline.ask(question, settings)`:
  - checks for words first;
  - with `backend == "langchain"`, `importlib.import_module("policy_qa.integrations.langchain.chain").ask_langchain(...)`;
  - `ModuleNotFoundError` on `langchain*` becomes `QueryError`, with the "isn't installed" message.
- `find`, the answer evaluation's threshold report and `model_calls_needed` follow the backend.
- `save_records` records `backend`.

- [ ] **Step 1: Write the failing tests:**
  - `test_langchain_backend_without_the_extra_errors_cleanly`: monkeypatch the import to fail (Review Focus 1);
  - `test_handmade_still_works_without_the_extra`;
  - `test_ask_langchain_backend_end_to_end_with_fakes`;
  - `test_ask_langchain_question_without_words_errors_before_any_call` (Review Focus 5);
  - `test_eval_answers_langchain_records_backend`;
  - `test_find_langchain_method`.
- [ ] **Step 2: Run** them. Expected: FAIL. **Step 3: Implement**, then **Step 4:** the five checks pass, with and without the extra. Commit on `feat/langchain-backend`, then merge.

---

### Task 6 [Claude, You decide]: Measure, decide, record

**Files:** `docs/eval/langchain-comparison.md`, `docs/decisions/ADR-002-langchain-comparison.md`, `README.md`.

- [ ] **Step 1 (free):** `uv run policy-qa index --langchain`, then `eval --retriever hybrid` and `eval --retriever langchain` on **dev**. Record recall@5, recall@20, MRR and the build time.
- [ ] **Step 2 (You decide):** with approval, `POLICY_QA_BACKEND=langchain uv run policy-qa eval --answers --details --yes` on dev. Compare it with `2026-12-30-123028-dev`, read every changed answer by hand, and time one question on each backend.
- [ ] **Step 3 (You decide):** with approval, run the test split **once**, for search (free) and answers (paid). Record it to report only.
- [ ] **Step 4:**
  - count the lines of code in each pipeline (search + answer path);
  - write the comparison, naming every component that differs: header removal, LangChain's BM25 tokenising, the 500-character splits, the ensemble weights and the web-page loading;
  - **the owner decides** which backend Stage 4 uses, and ADR-002 records it.
- [ ] **Step 5:** README "Stage 3b" section. A learning-note section only if the owner asks. Then a fresh review, a fix pass, CI passing, and the tag `stage-3b`.
