# Hybrid search (semantic + BM25) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Ownership:**
> - Every task is **[Claude]**: the owner asked Claude to write the code and explain it.
> - Steps marked **(You decide)** are the owner's: approving paid runs and choosing the default method.

**Goal:** Search with semantic + BM25 rankings merged by reciprocal rank fusion, selectable everywhere, and measured against semantic search on the dev questions before the owner picks the default.

**Architecture:**
- `retrieval/bm25.py` (`BM25Retriever`) and `retrieval/hybrid.py` (`HybridRetriever`, RRF over named retrievers) satisfy the existing `Retriever` protocol.
- `pipeline.retriever_for` learns `"bm25"` and `"hybrid"`.
- A `search_method` setting feeds `ask` and `eval --answers`. `find --method` and `eval --retriever bm25|hybrid|all` expose the new methods.
- No index files change: BM25 is built in memory from the saved passages.

**Tech Stack:** Python 3.12, uv, pytest, ruff, mypy, import-linter, Typer. No new dependencies.

**Spec:** `docs/design/2026-12-30-hybrid-search-design.md`

## Global Constraints

- **Everything in the earlier Global Constraints holds:**
  - the five checks before every merge;
  - a branch per task;
  - the commit trailer;
  - ASCII CLI output;
  - one `Error:` line, never a traceback;
  - no real model calls in tests;
  - every paid run is approved first.
- **BM25 settings, not tuned:**
  - `k1 = 1.5` and `b = 0.75`;
  - `idf = ln(1 + (N - df + 0.5) / (df + 0.5))`;
  - tokens come from `tokenize(text)` without `STOPWORDS`, falling back to all the query's tokens when every one is a stopword, as Stage 1 does.
- **RRF settings, not tuned:** `score = Σ 1 / (60 + rank)` over each retriever's top **100**. Equal scores keep the first retriever's order.
- **Explanations:**
  - BM25: `"bm25 matched: <terms in query order>"`;
  - hybrid: the ranks that found the passage, in retriever order, for example `"semantic #2, bm25 #5"` or `"bm25 #7"`.
- **`search_method: Literal["semantic", "bm25", "hybrid"] = "semantic"`** until the owner chooses. It never makes the index out of date.
- **The "Not found" threshold in `ask` always compares the best semantic similarity** with `answer_min_similarity`, whatever the method.

## Review Focus

1. **A question whose only words aren't in any passage** must give `[]` from BM25 (not an error), and hybrid still returns the semantic results. → test in Task 1 and Task 2.
2. **A question of only stopwords, or no words at all,** must give `Error:` for `bm25` and `hybrid` too, before any model call. → test in Task 3.
3. **A passage found by only one retriever** stays in the hybrid list, with an explanation naming only that retriever. → test in Task 2.
4. **`ask` with `search_method=hybrid` when the best semantic similarity is below the threshold** must say "Not found" without a model call, even if BM25 found word matches. → test in Task 3.
5. **The same passage found by both retrievers** appears once in the hybrid results, never twice. → test in Task 2.

---

### Task 1 [Claude]: BM25 keyword search (`retrieval/bm25.py`)

**Files:** Create `src/policy_qa/retrieval/bm25.py`. Test `tests/unit/retrieval/test_bm25.py`.

**Interfaces, Produces:** `BM25Retriever(k1: float = 1.5, b: float = 0.75)`, which satisfies `Retriever`:
- `index(chunks)` replaces anything indexed before.
- `search(query, k=5) -> list[SearchHit]`:
  - `score` is the BM25 score, best first; equal scores keep the indexing order;
  - only passages with a score above 0 are returned;
  - raises `QueryError` when `k < 1` or when `tokenize(query)` is empty;
  - returns `[]` when nothing is indexed or nothing matches.

- [ ] **Step 1: Write the failing tests.** Use three hand-made chunks: "budget for schools", "schools and schools and teachers" and "roads budget":
  - `test_is_a_retriever`;
  - `test_rare_word_counts_more`: for "teachers budget", the teachers passage ranks first, because "budget" is in 2 of 3 passages while "teachers" is in only 1;
  - `test_term_frequency_helps_but_saturates`: "schools" puts chunk 2 first, and its score is less than twice chunk 1's;
  - `test_score_matches_the_formula`: one passage and one term, with the score worked out by hand from the formula;
  - `test_stopwords_ignored_unless_all_stopwords`;
  - `test_unknown_word_gives_empty` (Review Focus 1);
  - `test_explanation_lists_matched_terms`;
  - `test_k_limits`, `test_k_below_one_raises`, `test_empty_query_raises`;
  - `test_nothing_indexed`, `test_index_replaces`.
- [ ] **Step 2: Run** them. Expected: FAIL (ImportError). **Step 3: Implement** with document frequencies from a `Counter`, and per-passage `Counter`s and lengths stored at `index` time. **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** on `feat/bm25`, then merge: `feat(retrieval): add BM25 keyword search`.

---

### Task 2 [Claude]: Rank fusion (`retrieval/hybrid.py`)

**Files:** Create `src/policy_qa/retrieval/hybrid.py`. Test `tests/unit/retrieval/test_hybrid.py`.

**Interfaces, Produces:** `HybridRetriever(retrievers: Mapping[str, Retriever], *, k_rrf: int = 60, depth: int = 100)`, which satisfies `Retriever`:
- `index(chunks)` indexes every child.
- `search(query, k=5)`:
  - asks each child for `depth` hits;
  - sums `1/(k_rrf + rank)` per `chunk_id`;
  - returns the best `k` as `SearchHit`s with `score` = the RRF sum and the explanation from Global Constraints;
  - `QueryError` from any child propagates, and `k < 1` raises `QueryError`.

- [ ] **Step 1: Write the failing tests** with two stand-in retrievers that return fixed hit lists:
  - `test_rrf_scores_and_order`: a passage at rank 1 and rank 3 scores `1/61 + 1/63`, and it is first;
  - `test_found_by_one_only_is_kept_with_one_rank` (Review Focus 3);
  - `test_each_passage_once` (Review Focus 5);
  - `test_ties_keep_first_retriever_order`;
  - `test_k_limits`, `test_k_below_one_raises`;
  - `test_child_query_error_propagates`;
  - `test_index_reaches_every_child`;
  - `test_semantic_plus_bm25_on_fixture_chunks`: with `FakeEmbedder` and BM25, a query whose words are only in BM25's index still returns the semantic hits (Review Focus 1).
- [ ] **Step 2: Run** them. Expected: FAIL. **Step 3: Implement**, then **Step 4: Run**. Expected: PASS.
- [ ] **Step 5: Commit** on `feat/hybrid`, then merge: `feat(retrieval): merge rankings with reciprocal rank fusion`.

---

### Task 3 [Claude]: Wire it into settings, `find`, `ask` and `eval`

**Files:**
- Modify: `src/policy_qa/pipeline.py`, `src/policy_qa/config.py`, `src/policy_qa/cli.py`, `src/policy_qa/evaluation/run_eval.py`, `.env.example`.
- Test: `tests/unit/test_config.py`, `tests/integration/test_index_cli.py`, `tests/integration/test_ask_cli.py`, `tests/integration/test_eval_cli.py`.

**Interfaces:**
- Consumes: `BM25Retriever`, `HybridRetriever`.
- Produces:
  - `Backend = Literal["semantic", "keyword", "bm25", "hybrid"]`.
  - `retriever_for(index, backend)`:
    - `bm25` is a `BM25Retriever` indexed on `index.chunks`;
    - `hybrid` is `HybridRetriever({"semantic": index.semantic, "bm25": <bm25>})`;
    - the semantic retriever isn't re-indexed.
  - `Settings.search_method`.
  - `pipeline.ask` searches with `retriever_for(index, settings.search_method)`, after running the threshold on `index.semantic.search(question, k=1)`.
  - `find --method semantic|bm25|hybrid|keyword` defaults to `settings.search_method`; `--keyword` means `--method keyword`. A bad value gives `Error:`.
  - `eval --retriever` accepts `bm25`, `hybrid` and `all` (all = keyword, semantic, bm25, hybrid, in that order).

- [ ] **Step 1: Write the failing tests:**
  - `test_search_method_default_and_choices` (a bad value is rejected);
  - `test_search_method_does_not_touch_the_manifest`;
  - `test_find_method_bm25_and_hybrid` (the hybrid explanation shows ranks);
  - `test_find_keyword_flag_still_works`;
  - `test_find_bad_method`;
  - `test_find_stopword_only_question_errors_for_every_method` (Review Focus 2);
  - `test_ask_uses_search_method`: the FakeLLM prompt holds the hybrid's passages;
  - `test_ask_hybrid_below_semantic_threshold_is_not_found_without_a_call` (Review Focus 4);
  - `test_eval_retriever_all_prints_four_rows`.
- [ ] **Step 2: Run** them. Expected: FAIL. Then **Step 3: Implement**, and **Step 4:** all five checks pass. Merge `feat: choose the search method everywhere (semantic, bm25, hybrid)`.

---

### Task 4 [Claude, You decide]: Measure, choose and record

**Files:** Create `docs/eval/hybrid-search.md`. Modify `src/policy_qa/config.py` (if the default changes), `README.md`.

- [ ] **Step 1 (free):** run `uv run policy-qa eval --retriever all` on **dev** and record the table.
- [ ] **Step 2 (You decide):** with the owner's approval of the printed cost, run `POLICY_QA_SEARCH_METHOD=hybrid uv run policy-qa eval --answers --details --yes` on dev. Answers are saved to `data/eval/runs/`. Record it beside the semantic re-score (section 7 of `docs/eval/stage-3-part-2.md`), and read the changed answers by hand.
- [ ] **Step 3 (You decide):** the owner chooses the default `search_method` from the dev numbers. If it changes, update `config.py`, test first.
- [ ] **Step 4 (You decide):** with approval, run the test split **once**: `eval --retriever all --split test` (free) and `eval --answers --split test --details --yes` (paid). Record them, to report only.
- [ ] **Step 5:**
  - README: add a short "Hybrid search" section (what it is, `find --method hybrid`, the dev and test tables), and update the module table and test count;
  - learning note: a short "Hybrid search" section added to `docs/learning-notes/stage-3-part-2.md`, drafted by Claude only if the owner asks.
- [ ] **Step 6:** commit on `docs/eval-hybrid`, then merge. A fresh reviewer reads the whole range, then a fix pass, CI passing, and the tag `stage-3-hybrid-search`.
