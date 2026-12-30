# Stage 3b: the LangChain comparison (design)

**Date:** 2026-12-30 · **Status:** Draft for approval · **Parent:** [architecture design](2026-12-01-architecture-design.md) §8 "Stage 3b" · Builds on [part 1](2026-12-28-stage-3-part-1-semantic-search-design.md), [part 2](2026-12-29-stage-3-part-2-answers-design.md), [hybrid search](2026-12-30-hybrid-search-design.md)

## 1. Intent: what and why

Rebuild the project's search-and-answer pipeline **the LangChain way**, and measure it against the
hand-built one with the same evaluation.

Why (architecture design §8):
- LangChain appears in many ML and AI job postings.
- The owner built every step by hand first, so they understand what LangChain automates.
- Measuring both with the same questions and checks makes the comparison a fact, not an opinion.

It ends with a decision record saying which pipeline the Stage 4 web app will use, and why.

## 2. Decided by the owner (2026-12-30)

| Decision | Choice |
|---|---|
| How much to rebuild | **The full answer chain**: loading, splitting, vector store, hybrid search *and* the prompt → Claude → text chain. Not search only, and not answers only |
| How to build it | **A native LangChain chain** (LCEL: `retriever → numbered sources → prompt → ChatAnthropic → text`), with *our* citation and figure checks on top, so `ask` and `eval --answers` work through a backend switch. Not LangChain pieces plugged into our pipeline, and not LangChain's ready-made RAG helpers |

## 3. Goals, non-goals, anti-goals

**Goals**
- A LangChain search and answer chain over the same 6 documents, selectable with one setting.
- Measured with the existing evaluations: search (free) and answers (paid, approved).
- A decision record at `docs/decisions/ADR-002-langchain-comparison.md`.

**Non-goals**
- LangChain agents, memory or tools.
- LangSmith or any hosted LangChain service.
- Changing the hand-built pipeline.
- Tuning LangChain's settings to the dev questions.

**Anti-goals**
- **A looser standard for LangChain.** Its answers must pass the same citation and figure checks and
  the same scoring.
- **LangChain leaking into the rest of the code.** Nothing outside `integrations/langchain/` may
  import it, and the project must work without it installed.
- **Spending money without approval.**
- **A comparison that hides why the numbers differ.** The write-up names the components that differ.

## 4. Constraints

- **Packages** (PyPI, 2026-12-30), all supporting Python 3.12:
  - `langchain-core` 1.9: chains, prompts, `InMemoryVectorStore`;
  - `langchain-community` 0.4: `PyPDFLoader`, `BM25Retriever` (needs `rank-bm25`);
  - `langchain-classic` 1.1: `EnsembleRetriever`, which moved here in LangChain 1.x;
  - `langchain-anthropic` 1.9: `ChatAnthropic`;
  - `langchain-huggingface` 1.3: `HuggingFaceEmbeddings`;
  - `langchain-text-splitters` 1.2.
- **An optional extra:** they are installed only with `uv sync --extra langchain`. CI installs the
  extra, so the LangChain tests run there. Locally they are skipped if it's missing.
- **The five checks.** A new import-linter contract forbids importing `langchain*` anywhere except
  `policy_qa.integrations.langchain`.
- **Credentials:** the same `ant auth login` sign-in. `ChatAnthropic` uses the official `anthropic`
  SDK underneath.

## 5. Approaches (for how to build it)

| Approach | Trade-off | Outcome |
|---|---|---|
| **A. Native LCEL chain + our checks** | The real LangChain experience; a fair measurement, because the same rules, checks and evaluation apply | **Chosen by the owner** |
| B. LangChain retriever and model client behind our existing interfaces | The cleanest isolation, but no LangChain chain is written | Rejected |
| C. LangChain's `create_retrieval_chain` helpers | The least code, but the most hidden; its default prompt doesn't number sources, which our checks need | Rejected |

## 6. How it works

```
policy-qa index --langchain:
  PyPDFLoader (pages) + our HtmlLoader (the 2 web pages) ─► RecursiveCharacterTextSplitter (per page)
  ─► HuggingFaceEmbeddings (MiniLM) ─► InMemoryVectorStore ─► saved to data/index/langchain/

ask / eval --answers with POLICY_QA_BACKEND=langchain:
  question ─► best vector score < 0.47? ─► "Not found" (no model call)
           ─► EnsembleRetriever(vector, BM25; RRF) top 20 ─► numbered sources ─► ChatPromptTemplate
           ─► ChatAnthropic ─► StrOutputParser ─► our check_answer ─► Answer
```

- **Loading.**
  - PDFs come from LangChain's `PyPDFLoader`, one LangChain `Document` per page. Its 0-based
    `page` is turned into our 1-based page number.
  - LangChain's own cleaning applies, so **our cross-page header removal is not used**. That is part
    of what is being compared.
  - The two State House web pages come from **our** `HtmlLoader`, as one `Document` each (page 1),
    because LangChain's HTML loaders would keep the site's menus and sidebars. The comparison
    write-up says so.
- **Splitting:** `RecursiveCharacterTextSplitter` per page, so every passage keeps its page, with
  `chunk_size = 500` characters and `chunk_overlap = 100`. This is Claude's call: 500 characters is
  about our 80 words, whereas LangChain's default of 4,000 characters would make the comparison
  meaningless.
- **Embeddings and vector store:**
  - `HuggingFaceEmbeddings` with the same `sentence-transformers/all-MiniLM-L6-v2`, normalised;
  - `InMemoryVectorStore` (cosine similarity), with no extra database;
  - the store is saved with its own `dump`/`load` to `data/index/langchain/`, together with a
    manifest (the model, the splitter settings, each document's checksum);
  - `policy-qa index --langchain` builds it. A missing or out-of-date LangChain index gives the same
    one-line errors as part 1.
- **Hybrid search:**
  - `EnsembleRetriever` over the vector retriever and LangChain's `BM25Retriever`, top 100 each;
  - it merges them with LangChain's own weighted rank fusion, with equal weights and its defaults;
  - LangChain's BM25 splits text on spaces and doesn't lower-case by default. That is kept as
    LangChain decides, and noted in the write-up;
  - the top **20** go to the model.
- **The chain (LCEL):**
  - `ChatPromptTemplate` uses **the same rules text** as ours (`generation.prompts.RULES`), then the
    numbered sources, then the question;
  - `ChatAnthropic(model=settings.llm_model, max_tokens=4000)`, at the same effort if
    `langchain-anthropic` supports it (§9);
  - `StrOutputParser`.
- **Our checks on top:** the reply goes through `check_answer` (citations, figures and "Not found"),
  with the passages turned into our `SearchHit`s. Errors become the same one-line `LLMError`s.
- **Not found:** the same threshold rule. If the best vector score is below 0.47, there is no model
  call.
- **The switch:**
  - a setting `backend: Literal["handmade", "langchain"] = "handmade"`;
  - `pipeline.ask` loads the LangChain chain **with a dynamic import**, so import-linter's
    "no LangChain outside integrations" rule holds, and a missing extra gives
    `Error: LangChain isn't installed: run uv sync --extra langchain`;
  - `eval --retriever langchain` compares search for free;
  - `eval --answers` with `POLICY_QA_BACKEND=langchain` compares answers;
  - saved answer files record the backend.

## 7. Measuring

1. **Free:** `eval --retriever hybrid` vs `eval --retriever langchain` on **dev**.
2. **Paid, with approval:** `eval --answers` on dev with `POLICY_QA_BACKEND=langchain`, about US$1.
   Compare it with the hand-built hybrid run (`2026-12-30-123028-dev`), read the differences by hand,
   and record **recall@20** as well as recall@5 (the review's suggestion).
3. **Once, with approval:** the test split, about US$0.50, to report only.
4. **Also measured:** how long one question takes, and how many lines of code each pipeline needs.
5. **The decision record** gives the results and which backend Stage 4 uses.

## 8. Who does what

Claude writes the code and explains it, writing spec tests first and watching them fail. The owner
approves paid runs and decides the Stage 4 backend. The learning-note section is drafted only if the
owner asks.

## 9. Decided vs left to the builder

**Decided:**
- everything in §2;
- the isolation rules (§4);
- our checks and scoring on top;
- the same model, rules, 20 passages and 0.47 threshold;
- the PDF loading and the two web pages from our loader;
- per-page splitting;
- measuring on dev first and test once.

**Calls made by Claude (the owner may override):**
- `chunk_size` 500 and `chunk_overlap` 100;
- `InMemoryVectorStore` rather than FAISS or Chroma;
- equal ensemble weights;
- LangChain's BM25 defaults kept;
- CI installs the extra;
- the dynamic import for the switch;
- `index --langchain`;
- ADR-002.

**Settled after the builder check (Claude's calls):**
- `ask`, the threshold check, titles and the cost estimate follow the `backend` setting.
- Saved answer files record `backend` as well as `search_method`.
- The LangChain chain always uses its ensemble search, so `search_method`, `chunk_max_words` and
  `passage_headers` don't apply to it. The write-up says so.
- Source labels in the prompt are the same as `build_prompt`'s (`[n] Title, page p` or
  `, web page`), so the prompt format can't explain a difference.
- `eval` gains **recall@20** next to recall@5 (fetching 20 results per question).
- Stop reasons are checked before the text is parsed (cut off, refused), raising the same
  `LLMError`s as our client.
- `integrations.langchain` has its own index paths, checksum check and "out of date" errors,
  because it may not import `pipeline`. The messages say `run policy-qa index --langchain`.
- mypy ignores missing `langchain_*` imports, so `mypy src` passes without the extra installed.
- The extra lists `rank-bm25` explicitly.
- **The plan's first task checks against the installed `langchain-anthropic`** that sign-in through
  `ant auth login` works (no key passed) and how effort and the fallback can be sent.

**Left to the builder:**
- How to pass effort and the refusal fallback through `ChatAnthropic`. If `langchain-anthropic` 1.9
  can't send `output_config`, say so in the write-up and use its defaults.
- Internal helpers, and the plan's task order.
