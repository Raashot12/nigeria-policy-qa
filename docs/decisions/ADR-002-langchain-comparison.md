# ADR-002: Our own pipeline or LangChain's, for the Stage 4 app

**Date:** 2026-12-30 · **Status:** Accepted (owner's decision)

## Context
Stages 1 to 3 built search and answering by hand. Stage 3b built the same thing with LangChain, using its
loaders, splitter, vector store, BM25, ensemble and answer chain, with the same embedding model, prompt,
Claude settings and answer checks. Stage 4 needs one of them behind the web app. Full results:
[the comparison](../eval/langchain-comparison.md).

## Options considered
- **Ours:** 30 of 33 answerable questions correct (10 of 11 on the test questions). About 475
  lines, all of it readable and tested here. No extra packages.
- **LangChain, as built:** 27 of 33 (8 of 11 on test). About 234 lines. Better search on the dev questions,
  worse on test. Its default BM25 splits only on spaces, so capital letters and punctuation stop words matching, and its passages are cut by characters.
- **LangChain, tuned:** our word splitting in its BM25, and its own threshold. Probably closer, but not
  measured, and the test questions have now been used, so a fair check would need new ones.

Both correctly refused all 8 unanswerable questions, and one timed question took about 21 seconds on each, start-up included.

## Decision
Use our own pipeline in Stage 4. Keep the LangChain version as an optional extra
(`uv sync --extra langchain`, `POLICY_QA_BACKEND=langchain`) for comparison.

## Consequences
- Good: the version with more correct answers on both question sets; a smaller install for the web app;
  no dependence on `langchain-community`, which its maintainers are retiring.
- Cost: we maintain about 240 more lines ourselves. The LangChain version also has to keep passing its tests.
- The gap is 3 questions out of 33, from single runs. Both sets also favour ours a little: dev chose its settings, and some test questions helped motivate hybrid search. If the library or the question set grows, measure again.
