# Stage 3 part 1: search evaluation

How well does search find the right page? Each result is scored against the golden question set
([`data/eval/golden_qa.jsonl`](../../data/eval/golden_qa.jsonl), 33 questions over the 6 library
documents). A result is right only when it comes from the expected document **and** page.

- **recall@5:** the share of questions whose right page is in the top 5 results.
- **MRR:** the average of 1/rank of the first right result (1.0 = always first; a miss counts 0;
  ranks beyond 10 count 0).

The questions are split into **dev** (22, used while improving search) and **test** (11, kept
back and scored once at the very end, design §8). Every change below was judged on dev only.

Run it yourself: `uv run policy-qa index`, then `uv run policy-qa eval` (add `--details` to see
each miss).

## 1. Baseline (2026-12-29)

Settings: `sentence-transformers/all-MiniLM-L6-v2`, passages of at most **150 words**, 1 sentence
of overlap. 6 documents, 202 pages, 646 passages.

| Retriever | Questions | recall@5 | MRR |
|---|---|---|---|
| keyword (Stage 1) | 22 | 0.82 | 0.57 |
| semantic | 22 | 0.68 | 0.43 |

**The surprise:** Stage 1's keyword search beat semantic search. The semantic misses
(`--details`) include short, plainly worded facts buried in long passages, such as the 2024
growth forecast (q02), "We cannot spend what we do not have" (q05) and the GIFMIS budget system
(q28). One likely reason: MiniLM was trained on short texts, and a 150-word passage mixes several
topics into one vector, blurring the meaning. The experiment tests that.

## 2. Experiment: passage size (2026-12-29)

One setting changed: `POLICY_QA_CHUNK_MAX_WORDS`. Everything else as in the baseline.

| Passage size | Passages | keyword recall@5 | keyword MRR | semantic recall@5 | semantic MRR |
|---|---|---|---|---|---|
| 50 words | 2,320 | 0.68 | 0.56 | **0.82** | **0.54** |
| 80 words | 1,408 | 0.77 | **0.62** | **0.82** | 0.49 |
| 150 words (baseline) | 646 | **0.82** | 0.57 | 0.68 | 0.43 |
| 250 words | 406 | 0.73 | 0.50 | 0.55 | 0.35 |

What it shows:
- **Semantic search gets steadily better as passages get shorter**, from 0.55 recall@5 at 250
  words to 0.82 at 80 and 50. Shorter passages are about one thing each, so their vectors are
  sharper.
- **Keyword search prefers longer passages** (best at 150 words): a long passage is more likely to
  contain every word of the question.
- With 22 questions, one question is worth about 0.05 of recall@5. So differences of one or two
  questions (for example 50 vs 80 words) are within noise.

**Chosen setting:** _to be decided by the owner (dev numbers only)._

## 3. Final check on the test questions

_Not run yet. It is run once, with the chosen setting, after the choice above._
