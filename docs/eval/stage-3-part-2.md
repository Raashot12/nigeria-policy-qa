# Stage 3 part 2: answer evaluation

How good are the written answers? `policy-qa eval --answers` asks the model every golden question
([`data/eval/golden_qa.jsonl`](../../data/eval/golden_qa.jsonl)) and every unanswerable one
([`data/eval/not_found.jsonl`](../../data/eval/not_found.jsonl)), then scores:

- **correct:** the share of answerable questions answered (status "answered") with the expected
  answer in the text. Matching ignores case, spaces and commas, and treats ₦ and N alike.
- **cited right:** among answered questions, the share that cite the golden document and page (or an
  `also` place).
- **not found:** the share of answerable questions answered "Not found" (giving up wrongly).
- **unverified:** the share whose citations didn't check out (never shown as an answer).
- **said not found:** the share of unanswerable questions correctly answered "Not found".

Every run that calls the model is approved by the owner first (the command shows the number of calls
and the cost). The questions and expected answers were written by Claude from the documents' text (see
[`data/eval/README.md`](../../data/eval/README.md)). Dev questions are used for improving, and the
test questions once at the end.

## 1. The similarity threshold (2026-12-30, free: no model calls)

If even the best passage scores below `answer_min_similarity`, the answer is "Not found" without
calling the model. The threshold is set to the lowest best score among the 22 dev answerable
questions, so none of them is cut off: **0.47** (q23, the minimum-wage question).

| Dev unanswerable question | Best score | Below 0.47? |
|---|---|---|
| n01 (2027 police budget) | 0.67 | no |
| n02 (2023 Works capital budget) | 0.65 | no |
| n04 (Lagos-Ibadan train ticket) | 0.48 | no |
| n05 (a minister's salary) | 0.62 | no |
| n08 (Super Eagles at the World Cup) | 0.41 | **yes**: "Not found" without a model call |

So the threshold catches only clearly unrelated questions. Wrong-year questions like n01 score
high, because the documents discuss the same topic, so the model itself has to say "Not found".

## 2. Baseline (2026-12-30, dev split; approved run: 26 model calls, about US$0.39)

Settings: `claude-opus-5-5`, effort `medium`, 8 passages per question, threshold 0.47; search as
chosen in part 1 (MiniLM, 80-word passages, no headers).

| Answers (22 dev questions) | correct | cited right | not found | unverified |
|---|---|---|---|---|
| baseline | **0.82** (18) | **0.95** | 0.14 (3) | **0.00** |

| Unanswerable (5 dev questions) | said not found |
|---|---|
| baseline | **1.00** (5 of 5, including the wrong-year questions n01 and n02) |

**Nothing was made up.** Every unanswerable question got "Not found", no answer had a citation that
failed the check, and all four misses failed safely ("Not found", or "the sources don't say").

**All four misses are search misses**: the passage holding the answer was not among the 8 the model
was given. (Ranks from `find`, no model calls.)

| Question | Rank of the right page | What the model did |
|---|---|---|
| q02 (2024 growth forecast) | 12 | "Not found" |
| q07 (2025 human-capital money) | not in the top 20 | "Not found" |
| q29 (new projects in 2025) | 17 | "The sources do not say…" (scored wrong) |
| q08 (the four 2026 objectives) | 2, but see below | "Not found" |

q08 shows a gap in part 1's page-level scoring. A web page counts as one page, so the 2026 speech's
"three practical commitments" passage counted as the right page, but the four objectives are in a
different passage of the same page, which wasn't retrieved. The model refused to present the
commitments as the objectives, which is the behaviour we want.

So the model is not the weak link: search is. Improvements should target which passages reach the
model.

## 3. Experiment: more passages per question (2026-12-30, dev; approved run: 26 calls)

One setting changed: `POLICY_QA_ANSWER_PASSAGES` from 8 to **20** (the owner's choice of option B).
Each prompt is about twice as long, so each answer costs roughly twice as much (about US$0.70 for
the run instead of US$0.39). The command's printed estimate still assumes 8 passages.

| Dev questions | correct | cited right | not found | unverified | unanswerable: said not found |
|---|---|---|---|---|---|
| 8 passages (baseline) | 0.82 (18) | 0.95 | 0.14 | 0.00 | 1.00 |
| **20 passages** | **0.95** (21) | **1.00** | 0.05 | 0.00 | **1.00** |

- q02, q08 and q29 are now answered correctly: their passages ranked 9-20, out of reach at 8.
- q07 is still "Not found": its passage isn't in the top 20, so this is a search problem that more
  passages can't fix.
- More passages didn't tempt the model into wrong-year or made-up answers: all 5 unanswerable
  questions still got "Not found", and no answer was unverified.

**Chosen setting: 20 passages** (owner's decision, 2026-12-30, from the dev numbers). It is now the
default (`answer_passages` in `src/policy_qa/config.py`).

## 4. Final check on the test questions (2026-12-30, run once; approved: 13 model calls)

Settings: `claude-opus-5-5`, effort `medium`, 20 passages, threshold 0.47.

| Answers | Split | Questions | correct | cited right | not found | unverified |
|---|---|---|---|---|---|---|
| 20 passages | dev | 22 | 0.95 | 1.00 | 0.05 | 0.00 |
| 20 passages | **test** | 11 | **0.73** (8) | **1.00** | 0.27 (3) | **0.00** |

| Unanswerable | Split | Questions | said not found |
|---|---|---|---|
| 20 passages | dev | 5 | 1.00 |
| 20 passages | **test** | 3 | **1.00** |

On the kept-back questions, 8 of 11 were answered correctly. Every answer cited the right place, and
nothing was made up. The 3 misses are again **search misses**: the passage holding the answer
wasn't among the 20 the model saw, so it rightly said "Not found".

| Question | Rank of the passage with the answer |
|---|---|
| q03 ("the gap between spending and revenue planned for 2024", meaning the deficit) | not in the top 50 |
| q06 (2025 national security allocation; the 2025 signing remarks) | not in the top 50 |
| q27 (the date to submit 2025 budgets online) | 40 |

## 5. What this part shows

- **The answering step is safe.**
  - Across 41 model answers (dev and test), not one was made up or wrongly cited.
  - All 8 unanswerable questions, including wrong-year ones, got "Not found".
  - The year rule held: given the 2026 security figure for a 2025 question, the model refused it.
- **Search is the limit.** Every miss in both runs was a passage search didn't reach. The next
  improvements belong in retrieval, each one measured:
  - hybrid search (keyword + semantic), which would likely catch q27 ("GIFMIS", "not later than")
    and other exact-word questions;
  - a stronger embedding model, for plain-English questions like q03;
  - smaller or page-aware passages for one-page web documents (q06, q08).
- **The dev numbers flattered again** (0.95 vs 0.73), as in part 1: one more reason to keep test
  questions back. With 11 test questions, one question is worth 0.09.
