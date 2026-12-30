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
