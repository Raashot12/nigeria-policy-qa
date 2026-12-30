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
