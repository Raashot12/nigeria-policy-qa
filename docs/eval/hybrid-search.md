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

## 2. Answers (2026-12-30, dev; approved run: 26 calls, estimated at no more than US$0.98)

`POLICY_QA_SEARCH_METHOD=hybrid uv run policy-qa eval --answers --details`, with everything else as in
part 2's re-score: Claude Opus 5.5, effort medium, 20 passages, threshold 0.47, strict matcher and
figure check. Answers saved: [`data/eval/runs/2026-12-30-123028-dev.jsonl`](../../data/eval/runs/2026-12-30-123028-dev.jsonl).

| Dev (22 questions) | semantic (part 2 re-score) | **hybrid** |
|---|---|---|
| correct (strict matcher) | 0.91 (20) | 0.91 (20) |
| cited at least one right place | 1.00 | 0.95 |
| gave up wrongly ("not found") | 0.05 (q07) | **0.00** |
| failed the citation or figure check | 0.00 | 0.00 |
| unanswerable: said "not found" (5) | 5 of 5 | **5 of 5** |
| **correct, read by hand** | 21 of 22 | **22 of 22** |

- **q07 is fixed.** Semantic search never reached the 2025 signing remarks (rank 23). Hybrid did, and
  the answer is right: ₦5.70 trillion for human capital development, citing the right page.
- **q04 is right but not credited.** The question ("Loans to help students pay for university")
  names no year. The answer describes the student loan fund from the 2026 documents, while the key
  expects the 2024 speech's "Student Loan Scheme". That is also why "cited right" drops to 0.95.
- **q23** is the same strict-matcher false negative as before (a right answer: "rise by about 60%").
- No answer failed the citation or figure check, and every unanswerable question still got "not
  found". Hybrid search didn't make the model guess more.
