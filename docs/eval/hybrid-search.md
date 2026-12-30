# Hybrid search: evaluation

Does merging semantic search with BM25 keyword search (reciprocal rank fusion) find the right
passages more often, and does that give better answers? The settings were fixed in advance, not
tuned: BM25 k1 = 1.5, b = 0.75; RRF k = 60, top 100 from each. See the
[design](../design/2026-12-30-hybrid-search-design.md). Dev questions are used for choosing; the
test questions once, to report.

## 1. Search only (2026-12-30, dev, free)

`uv run policy-qa eval --retriever all`: 80-word passages, MiniLM, the corrected golden set.

| Retriever | recall@5 | MRR |
|---|---|---|
| keyword (Stage 1: share of the question's words) | 0.77 | 0.62 |
| semantic (part 1's choice) | 0.82 | 0.54 |
| bm25 (rare words count more) | 0.77 | 0.63 |
| **hybrid** (semantic + bm25, RRF) | **0.86** | **0.66** |

Hybrid gets the right page into the top 5 for one more dev question than semantic search, and
ranks right pages higher overall. With 22 questions, one question is worth about 0.05.
