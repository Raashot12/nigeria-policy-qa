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

So both pipelines can send Claude the same settings, and the model call can't explain a difference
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
