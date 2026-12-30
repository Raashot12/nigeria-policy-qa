# Stage 3b: LangChain vs the hand-built pipeline

See the [design](../design/2026-12-30-stage-3b-langchain-design.md).

## 0. What the installed LangChain can do (2026-12-30, checked without any network call)

Versions: langchain-core 1.9.8, langchain-community 0.4.2, langchain-classic 1.1.0,
langchain-anthropic 1.9.3, langchain-huggingface 1.3.0, langchain-text-splitters 1.2.0,
rank-bm25 0.2.2.

- **Sign-in:** `ChatAnthropic` without a key passes none on, so the `anthropic` SDK underneath finds
  the `ant auth login` sign-in, exactly as our own client does.
- **Effort:** `ChatAnthropic(output_config={"effort": "medium"})` reaches the request unchanged.
- **Refusal fallback:** `betas=["server-side-fallback-2026-07-01"]` with
  `model_kwargs={"fallbacks": "default"}` reaches the request too, on the beta endpoint.

So both pipelines can send Claude the same settings, so the settings can't explain a difference
between them.
- **A maintenance warning:** importing `langchain-community` 0.4.2 (which supplies `PyPDFLoader` and
  `BM25Retriever`) prints that the package "is being sunset and is no longer actively maintained",
  and points to standalone packages instead.

## 1. Search only (2026-12-30, dev, free)

LangChain's index: 6 documents, 202 pages, 1,394 passages, built in 2 min 7 s (measured while the
test suite was also running, so it is an upper figure).

| Retriever (22 dev questions) | recall@5 | recall@20 | MRR |
|---|---|---|---|
| keyword | 0.77 | 0.82 | 0.62 |
| semantic | 0.82 | 0.95 | 0.54 |
| bm25 | 0.77 | 0.91 | 0.63 |
| hybrid (ours, the default) | 0.86 | 0.95 | 0.66 |
| **langchain** | **0.91** | **1.00** | **0.73** |

- **LangChain's search scores higher on every measure.** One question is worth 0.05, so the
  recall gaps are one question each: a small lead, not proof.
- Neither search puts the right page in its top 5 for q04. LangChain finds q14 and q23, which ours
  misses, and misses q17, which ours finds.
- **Speed:** with everything loaded, one search takes about 16 ms with ours and 78 ms with
  LangChain (median of 15). Both are far shorter than the model call.
- **The "not found" threshold (0.47) was chosen on our own passages.** On LangChain's passages q32,
  an answerable question, scores 0.467, just under it, so it will be answered "not found" without a
  call. The unanswerable n04 scores 0.468, so no threshold separates the two. The comparison keeps
  0.47 for both, as the design says; this costs LangChain one dev question.

## 2. Answers (2026-12-30, dev; approved run: 24 calls, estimated at US$0.90)

`POLICY_QA_BACKEND=langchain uv run policy-qa eval --answers --details --yes`. Same model, effort, rules,
20 passages, 0.47 threshold and checks as our own run. Answers saved:
[`2026-12-30-162211-dev.jsonl`](../../data/eval/runs/2026-12-30-162211-dev.jsonl), compared with ours,
[`2026-12-30-123028-dev.jsonl`](../../data/eval/runs/2026-12-30-123028-dev.jsonl).

| Dev (22 questions) | ours (hybrid) | langchain |
|---|---|---|
| correct (strict matcher) | **0.91** (20) | 0.86 (19) |
| cited at least one right place | 0.95 | **1.00** |
| gave up wrongly ("not found") | **0** | 1 (q32) |
| failed the citation or figure check | **0** | 1 (q25) |
| unanswerable: said "not found" (5) | 5 of 5 | 5 of 5 |
| right in substance, read by hand | **22 of 22** | 21 of 22 |
| right **and** shown to the user | **22 of 22** | 20 of 22 |

Better search scores did not give better answers here. The results that changed:

- **q04: LangChain is better.** It finds the 2024 speech's Student Loan Scheme, which our search
  leaves outside the model's 20 passages. (Our answer, from the 2026 documents, is also right.)
- **q25: right, but refused by our figure check.** The answer dates a list of food prices to "early
  2024" and cites source 6. The date is in the passage before it (source 2, same page): the
  500-character split separated the list from its date, and the answer cited only the list.
- **q32: "not found" without a call**, because its best similarity (0.467) is just under a threshold
  chosen on our passages, as section 1 predicted.
- **q23** is the usual false negative of the strict matcher, for both ("rise by about 60%").
- In q10 and q17 LangChain's answer tells the reader that its excerpt is cut off: another effect of
  splitting by characters. Our passages end at sentence ends.

These are single runs, and one question is worth 0.05, so the difference is small.

### Timing, and a question LangChain missed (2 calls, estimated at US$0.08)

"How much is allocated to defence and security in the 2026 budget?", the whole command from start to
finish, once each: ours 20.9 s, LangChain 21.5 s. No real difference: starting up and the model take
nearly all of it.

The answers did differ. Ours gave the right figure (5.41 trillion naira, 2026 speech). **LangChain said
"not found".** The passage is 7th in our search and 42nd in LangChain's, so the model never saw it.
LangChain's vector search ranks it 18th, but its BM25 ranks it 1,107th: that BM25 splits text on spaces
and compares words exactly, so capital letters and attached punctuation stop words matching ("defence"
and "Defence", "budget" and "budget?"). Given our word splitting, the same BM25 ranks it 30th. This is
one question outside the golden set, picked to time the commands, so it isn't in the scores; it shows
a weakness that the 22 dev questions don't.

## 3. Final check on the test questions (2026-12-30, run once; approved: 13 model calls)

Nothing was changed after seeing these results.

| Search, test (11) | recall@5 | recall@20 | MRR |
|---|---|---|---|
| keyword | 0.64 | 0.91 | 0.38 |
| semantic | 0.73 | 0.73 | 0.40 |
| bm25 | 0.64 | 0.91 | 0.39 |
| **hybrid (ours)** | **0.73** | **0.91** | **0.56** |
| langchain | 0.45 | 0.82 | 0.28 |

Answers (saved: [`2026-12-30-163701-test.jsonl`](../../data/eval/runs/2026-12-30-163701-test.jsonl), compared
with our run [`2026-12-30-125513-test.jsonl`](../../data/eval/runs/2026-12-30-125513-test.jsonl)):

| Test (11 questions) | ours (hybrid) | langchain |
|---|---|---|
| correct (strict matcher, and read by hand) | **0.91** (10) | 0.73 (8) |
| cited at least one right place | 1.00 | 1.00 |
| gave up wrongly ("not found") | **1** (q03) | 3 (q03, q06, q09) |
| failed the citation or figure check | 0 | 0 |
| unanswerable: said "not found" (3) | 3 of 3 | 3 of 3 |

- **LangChain's lead on dev did not hold.** On the test questions its search is behind ours
  on every measure, so the dev search scores alone would have pointed the other way. (The dev answers
  already leaned slightly to ours.)
- **The test set isn't neutral.** Part 2 missed q03, q06 and q27 (all test questions), and those misses
  were part of the reason for building our hybrid search; q06 was also our first real demo question. No
  setting was tuned on them, but q06 is one of the two questions that separate the versions. Without it
  the test score is 9 against 8, of 10.
- **q06 (national security, 2025) and q09 (defence and security, 2026)** are the difference, and the
  cause is the same as for the timing question. Where the passage with the figure ranks:

  | Question | our hybrid | LangChain | its vector search | its BM25 | its BM25 with our word splitting |
  |---|---|---|---|---|---|
  | q06 | 13 | not in the top 100 | 84 | 749 | 19 |
  | q09 | 7 | 26 | 7 | 907 | 12 |

  The last column was measured afterwards, to explain the result. It isn't used by the app.
- **Capital letters alone don't explain it.** The same free search on the 11 test questions, changing only
  how LangChain's BM25 splits words (found by the final review, then measured again):

  | LangChain's BM25 | top 5 | top 20 | MRR | q06 rank | q09 rank | timing question rank |
  |---|---|---|---|---|---|---|
  | default | 5 | 9 | 0.28 | 154 | 26 | 42 |
  | lower case only | 6 | 8 | 0.23 | 153 | 14 | 44 |
  | our word splitting | 7 | 9 | 0.41 | 12 | 5 | 9 |
  | (our hybrid search) | 8 | 10 | 0.56 | 13 | 7 | 7 |

  Our word splitting (case, punctuation and common words) would bring all three passages into the model's
  20, but it closes only part of the search gap.
- **q03 beats both.** "The gap between spending and revenue" never says "deficit".

## 4. Both sets together

| All 33 answerable questions | ours (hybrid) | langchain |
|---|---|---|
| right page in the top 5 | 27 | 25 |
| right page in the top 20 | 31 | 31 |
| correct (strict matcher) | **30** | 27 |
| unanswerable: said "not found" (8) | 8 | 8 |

The dev questions were used to choose our settings, and some test questions helped motivate our hybrid search, so both sets favour ours a little. Each answer comes from a
single run, and three questions out of 33 is a modest gap, not proof.

## 5. What differs, and what it cost

| Part | Ours | LangChain version | Effect seen |
|---|---|---|---|
| PDF reading | page text, repeated headers removed | `PyPDFLoader`, headers kept | not measured separately |
| Web pages | our `HtmlLoader` | the same `HtmlLoader` | none: shared |
| Splitting | whole sentences, up to 80 words | up to 500 characters, cut anywhere | q25 lost its date; q10 and q17 mention cut-off excerpts |
| Keyword search | BM25, lower case, common words dropped | BM25, split on spaces: case and punctuation kept | q06 and q09 lost |
| Merging | rank fusion, equal weights | rank fusion, weights 0.5 / 0.5 | the same idea |
| "Not found" threshold | 0.47, chosen on these passages | 0.47, not re-chosen | q32 lost |
| Prompt, model settings, checks | shared | shared | none expected, though single runs vary |

- **Code:** 475 lines for our search and answer path, 234 for LangChain's (no blanks, comments or
  docstrings). LangChain's version also leans on parts of ours that aren't in its count: the prompt, the
  answer check, the error messages, the library list and the web loader.
- **Fixable:** `BM25Retriever` accepts another word splitter in one argument, and the threshold could be
  re-chosen. This compares LangChain's defaults with a pipeline tuned on these documents; it doesn't show
  that LangChain can't do better.
- **Maintenance:** `langchain-community`, which supplies the PDF loader and BM25, is being retired.
