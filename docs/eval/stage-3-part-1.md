# Stage 3 part 1: search evaluation

How well does search find the right page? Each result is scored against the golden question set
([`data/eval/golden_qa.jsonl`](../../data/eval/golden_qa.jsonl), 33 questions over the 6 library
documents). A result is right only when it comes from the expected document **and** one of the
expected pages. A web page counts as one page, so for the 7 questions about the two State House
pages, "right page" just means "right document".

**Who wrote the questions:** Claude, at the owner's request (the design had the owner writing
them). They were written on 2026-12-29 from the documents' own text, before any search was run
on the real library, and a script checked that every evidence quote is on the page it names. The
same assistant built the search, so read the numbers with that in mind.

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

**Chosen setting: 80 words** (owner's decision, 2026-12-29). 50 and 80 words tie on semantic
recall@5; the MRR gap is about one question, within noise. 80 words gives each result more context
to read, which matters in part 2 when answers are written from these passages. It is now the
default (`chunk_max_words` in `src/policy_qa/config.py`).

## 3. Final check on the test questions (2026-12-29, run once)

Settings: 80-word passages, 1 sentence of overlap; 1,408 passages.

| Retriever | Split | Questions | recall@5 | MRR |
|---|---|---|---|---|
| keyword | dev | 22 | 0.77 | 0.62 |
| semantic | dev | 22 | 0.82 | 0.49 |
| keyword | **test** | 11 | **0.55** | **0.29** |
| semantic | **test** | 11 | **0.55** | **0.29** |

_Section 6 corrects this section: the answer key missed pages that repeat the same fact, and two
of the misses below were misdiagnosed. The numbers in this table are the original ones._

**On the kept-back questions, semantic search did no better than keyword search, and both did
much worse than on dev.** That is what the test split is for: the dev numbers flattered the
system. Part of the gap is the small test set (one question is worth 0.09 of recall@5), and part
is that the passage size was chosen to suit the dev questions.

What the test misses show (`policy-qa eval --split test --details`):
- **The right topic, the wrong year.** q06 asks for the 2025 security allocation, and search
  returns the 2026 speech. (q21 was listed here too, but see section 6: the page it found does
  state the 2025 figure.)
- **Next-door pages.** q27 (the submission deadline, page 27) finds pages 24 and 26 of the same
  circular: the right section, the wrong page.
- **Plain-English questions about formal text.** q03 ("the gap between spending and revenue")
  never says "deficit", and both retrievers miss it. (q33 was listed here too, but see section 6:
  both retrievers did find the section, on another page that repeats it.)

## 4. What to carry into part 2

- Semantic search with 80-word passages is the default; keyword search stays available
  (`policy-qa find --keyword`) and is often as good, so combining the two (hybrid search) is a
  measured experiment worth trying later.
- The year problem is **not fixed** (section 5). Two simple fixes were tried and neither was
  clearly better. Part 2 should treat it as a design question: for example, let the person say
  which budget year they mean, or measure a stronger embedding model. Without a fix, answers in
  part 2 could quote the wrong year's figures.
- 33 questions are too few to tell small changes apart. Adding questions, especially in plain
  English, would make future comparisons more reliable. New questions start as dev; the 11 test
  questions have now been used and should only be re-run to report, never to tune.

## 5. Experiment: the year problem (2026-12-29, after the final check)

The test misses showed search mixing up years (section 3). Two fixes were tried, judged on the
**dev** questions only. (The test questions revealed the problem, so they are no longer a clean
held-out check for this experiment and were not re-run.)

**A. Passage headers:** each passage is embedded together with its document's title, for example
"FGN 2025 Budget Call Circular\n" + the passage, so the year becomes part of its meaning. Results
still show only the passage. Setting: `POLICY_QA_PASSAGE_HEADERS`.

**B. Year bonus (throwaway spike, not kept):** on top of A, the top 20 results were re-sorted after
adding 0.1 to passages whose title or text contains the year named in the question. The 0.1 was
fixed in advance, not tuned.

| Semantic search, dev | recall@5 | MRR |
|---|---|---|
| 80 words, no headers (chosen setting) | **0.82** | 0.49 |
| A. with passage headers | 0.73 | **0.53** |
| A + B. headers and year bonus | 0.68 | 0.51 |

Split by whether the question names a year (11 dev questions each):

| | names a year: recall@5 | MRR | no year: recall@5 | MRR |
|---|---|---|---|---|
| no headers | 0.73 | 0.46 | **0.91** | **0.51** |
| with headers | 0.73 | **0.58** | 0.73 | 0.47 |

What it shows:
- **Headers do what they were meant to:** for questions that name a year, the right page ranks
  higher (MRR 0.46 to 0.58).
- **But they cost the other questions** (recall@5 0.91 to 0.73): the title words take up part of
  each short passage's meaning. Overall it's a wash, and with 11 questions per group (one
  question is worth 0.09) none of these differences is reliable.
- **The year bonus made things slightly worse**, so it was dropped.

**Decision:** headers stay in the code as a tested option but are **off** by default; the year
problem stays open for part 2.


## 6. Correction to the answer key (2026-12-29, after the final review)

The final code review found that some documents print the same fact on more than one page, and
the answer key listed only one of them. So finding the other page was scored as a miss:

- q01 ("Budget of Renewed Hope") is on pages 1, 2 and 3 of the 2024 speech, not only 1 and 2.
- q32 (climate-smart infrastructure) is on pages 22 and 36 of the Call Circular.
- q33 (partnership/PPP rules) is on pages 16 and 34 of the Call Circular.

The three keys were widened to every page holding the evidence quote. A test now checks this for
every question (`test_every_page_holding_the_evidence_is_accepted`). Nothing was tuned: the
setting chosen on dev (80 words, no headers) stays. The test questions were re-run only to report
the corrected numbers.

| Retriever | dev recall@5 | dev MRR | test recall@5 | test MRR |
|---|---|---|---|---|
| keyword, original key | 0.77 | 0.62 | 0.55 | 0.29 |
| keyword, corrected key | 0.77 | 0.62 | **0.64** | **0.38** |
| semantic, original key | 0.82 | 0.49 | 0.55 | 0.29 |
| semantic, corrected key | 0.82 | **0.54** | **0.64** | **0.32** |

**q21: the owner decided to accept both documents.** It asks for the expected daily oil output
for 2025. The key expected only the 2025-2027 MTEF (page 34), but semantic search's first result,
the 2026-2028 MTEF page 34, says "down from the 2025 projection of 2.12mbpd": the right figure for
the right year, in the following year's document. The golden set can now list such places
(`"also": [{"doc_id": ..., "pages": [...]}]`), and q21 accepts both.

| Retriever, with q21 accepting both | test recall@5 | test MRR |
|---|---|---|
| keyword | 0.64 | 0.38 |
| semantic | **0.73** | **0.40** |

What changes in the conclusions:
- On the kept-back questions semantic search is now slightly ahead (0.73 vs 0.64 recall@5, one
  question), and both remain well below dev. The main lesson stands: the dev numbers flattered
  the system.
- **The evidence for the year problem is thinner than section 3 said.** Only q06 is a clear case
  (the 2026 speech has no 2025 security figure). Section 5's year/no-year split used the original
  key, but none of the three corrected questions names a year, so its year-question numbers are
  unchanged.
- The experiments in sections 2 and 5 were scored with the original key. All settings were
  compared under the same key, so the comparisons hold. Absolute numbers are a little low where
  q01 and q32 (dev) are involved.
