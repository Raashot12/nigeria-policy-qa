# Hybrid search: semantic + BM25 (short design)

**Date:** 2026-12-30 · **Status:** Draft for approval · **Builds on:** [Stage 3 part 1](2026-12-28-stage-3-part-1-semantic-search-design.md), [part 2](2026-12-29-stage-3-part-2-answers-design.md) · Comes before Stage 3b (LangChain)

## Intent and why

Part 2 showed that answering is safe and that **search is the limit**: almost every wrong or missing
answer was a passage search never handed to the model (q03, q06, q07, q27). The owner chose to
improve search first, with **hybrid search**: run meaning-based (semantic) search and keyword search,
then merge their rankings. Each catches what the other misses:
- keyword search finds rare exact words, such as "GIFMIS" or "not later than";
- semantic search finds the same meaning in different words.

The owner learns BM25, the classic search-engine keyword score, and rank fusion, both built by hand.
Then Stage 3b compares the whole thing with LangChain.

## Decided by the owner (2026-12-30)

- **Approach A:** semantic + a **new hand-built BM25** keyword search, merged with **reciprocal rank
  fusion (RRF)**.
- Not B (semantic + Stage 1 keyword), and not C (a re-ranker model), which stays a possible later
  experiment.

Free evidence, on the dev questions only (throwaway check, 2026-12-30):

| dev | recall@5 | recall@20 | MRR |
|---|---|---|---|
| semantic (now) | 0.82 | 0.95 | 0.54 |
| BM25 alone | 0.77 | 0.91 | 0.63 |
| hybrid semantic + BM25 | 0.86 | 0.95 | 0.66 |

## Goals, non-goals, anti-goals

- **Goals:**
  - `BM25Retriever`, a `Retriever` with BM25 scoring;
  - `HybridRetriever`, which merges any retrievers' rankings with RRF;
  - `find`, `ask` and `eval` can use `semantic`, `bm25`, `hybrid` or `keyword`;
  - measured with the existing evals.
- **Non-goals:**
  - a re-ranker model;
  - a different embedding model;
  - tuning BM25 or RRF parameters to the 22 dev questions;
  - year filters;
  - changes to chunking or the index files.
- **Anti-goals:**
  - choosing settings from test numbers;
  - a hybrid that hides why a passage was found;
  - spending money without approval;
  - changes that make the index out of date for no reason.

## How it works (Claude's calls, the owner may override)

- **BM25** (`retrieval/bm25.py`):
  - Words come from Stage 1's `tokenize`, without `STOPWORDS`.
  - Each word's rarity is `idf = ln(1 + (N - df + 0.5) / (df + 0.5))`, where N is the number of
    passages and df the number containing the word.
  - A passage scores the sum, over the question's words it contains, of
    `idf · tf·(k1+1) / (tf + k1·(1 − b + b·len/avg_len))`, with the standard **k1 = 1.5, b = 0.75**
    (not tuned). Here tf is how often the word appears in the passage, len is the passage's length,
    and avg_len the average length.
  - Its explanation lists the matched words, as Stage 1's does.
  - It is built in memory from the saved passages on each load: about a second for 1,408 passages.
    No new index files.
- **RRF** (`retrieval/hybrid.py`):
  - Each passage scores `Σ 1/(60 + rank)` over the retrievers that found it in their top 100, with the
    standard **k = 60** (not tuned).
  - The explanation shows both ranks, for example `"semantic #2, bm25 #5"`.
  - Ties keep semantic order.
- **Settings:** `search_method` (`semantic` | `bm25` | `hybrid`, default **`semantic`** until the owner
  chooses from the dev numbers). It is used by `ask` and `eval --answers`. It doesn't touch the
  index.
- **"Not found" threshold:** it still compares the **best semantic similarity** (0.47), whatever the
  method, because RRF scores aren't on the same scale as similarities.
- **Commands:**
  - `find --method semantic|bm25|hybrid|keyword` (default from settings); `--keyword` still works.
  - `eval --retriever` accepts `bm25`, `hybrid` and `all`, and prints one row each.
  - `eval --answers` uses `search_method`.

## Measuring

1. **Free:** `eval --retriever all` on **dev**.
2. **Paid, with approval:** `eval --answers` on dev with `POLICY_QA_SEARCH_METHOD=hybrid`, about
   US$1.
3. **The owner chooses** the default `search_method` from the dev numbers.
4. **Once, with approval:** test split for retrieval (free) and answers (about US$0.50), to report
   only.

Results go in a new `docs/eval/hybrid-search.md`. Every paid run's answers are saved, as now.

## Who does what

Claude writes the code and explains it, and writes spec tests first, watching them fail. The owner
approves paid runs and chooses the default.

## Left to the builder

Internal helpers, the exact output layout beyond the fields named, and the plan's task order.
