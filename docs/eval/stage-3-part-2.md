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
