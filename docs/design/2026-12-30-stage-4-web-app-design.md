# Stage 4: the public web app (design)

**Date:** 2026-12-30 · **Status:** Approved 2026-12-31 · **Parent:** [architecture design](2026-12-01-architecture-design.md) §8 "Stage 4" · Builds on [answers](2026-12-29-stage-3-part-2-answers-design.md), [hybrid search](2026-12-30-hybrid-search-design.md), [ADR-002](../decisions/ADR-002-langchain-comparison.md)

## 1. What it is for

A public page, linked from the owner's CV and LinkedIn. A visitor asks about the Nigerian federal budget
(2024 to 2026) in plain English and gets a short answer whose sources they can open and check.

**Done when:** the public link works for someone who isn't signed in; an example question shows a cited
answer at once; a new question gets a checked answer or a clear "not found"; every source opens the official
document; and the owner cannot be charged more than US$20 a month.

## 2. Decided by the owner

| Decision | Choice |
|---|---|
| Who pays | The owner, at most **US$20 a month**. Search, charts and examples work when the limit is reached |
| Host | **Streamlit Community Cloud**, after a small trial that checks memory |
| Pipeline | Our own, not LangChain (ADR-002) |

## 3. Approaches considered

| Approach | Trade-off | |
|---|---|---|
| **Streamlit on Community Cloud** | Least work and all Python; memory is tight | **Chosen** |
| Streamlit on Hugging Face Spaces | 16 GB of memory, but US$9 a month and Docker | The fallback if the trial fails |
| FastAPI and a custom page on Vercel | Fully custom look; more to build, and PyTorch has to be replaced | Rejected for now |

## 4. Not included

- **Visitors uploading PDFs** (in the original design): it sends strangers' files to Claude on the owner's
  account, uses more memory, and our accuracy scores wouldn't apply. It may come later.
- Accounts, saved history, follow-up questions, streaming, LangChain, and a Dockerfile.

## 5. What visitors see

```text
Ask the Nigerian Federal Budget                          2024-2026
[ Ask ]   [ Explore the numbers ]   [ About ]

Try: (Defence in 2026?) (2026 oil price?) (2025 budget deadline?) ...
[ Type your question...                                     ] [Ask]

According to the 2026 Budget Speech, defence and security receives 5.41 trillion naira [1].
Sources
[1] 2026 Budget Speech, web page        "Defence and security: 5.41 trillion..."   Open the web page
New questions left today: 12
```

- **Ask:** about six example questions, a question box (at most 300 characters), the answer, and its cited
  sources with an excerpt and a link. The Budget Office's links download the PDF, so a link can't open at a
  page: it reads "Download the PDF, then go to page N". Web pages open directly.
- **When there's no answer:** "not found" says what the library covers. An answer that fails our checks is
  never shown; the three closest passages are, as `policy-qa ask` does.
- **Explore the numbers:** the Stage 2 charts: top ministries by year, and one ministry over time, each
  with an inflation switch. The charts are live (Altair, not matplotlib pictures): they show each figure on
  hover or tap. Each has its figures in a table below it, always open. (Owner's request, 2027-01-01.)
- **Layout (owner's request, 2027-01-01):** like ChatGPT. The sidebar holds the logo, "New chat", the other
  pages and this visit's chats. The first view has the question box in the middle with the examples below; then
  questions sit on the right with answers under them, and the box stays at the bottom. Each question is still
  answered on its own, without the earlier ones. Chats last for the visit and are never saved.
- **Light and dark:** the page follows the visitor's device, and a "Light / dark" button changes it. The
  browser remembers the choice. (Owner's request, 2027-01-01.)
- **About:** what it covers, how it checks answers, the measured scores with their limits, that it isn't an
  official government service, that questions are sent to Anthropic's API, and a link to the code.

## 6. Protecting the money and the key

1. **The hard stop is at Anthropic.** The app gets its own Console workspace and key, with a US$20 monthly
   limit. Every other limit below is a courtesy that spreads the money out.
2. **In the app:** 15 new questions a day for everyone, and 3 per visit. At about 4 US cents each, that is
   about US$18 a month. A question is counted at the moment Claude is called, so one that needs no call (for
   example, "not found" by the threshold) is never counted.
3. **Free answers:** examples use saved answers. A question already asked since the app started is answered
   from memory.
4. **The key** is entered by the owner in Streamlit's Secrets box. It never goes in the repo, a page, a log or
   this chat. Error pages show no technical details (`showErrorDetails = "none"`). `.streamlit/secrets.toml`
   is git-ignored, and an automatic check refuses anything that looks like a key.
5. **When the monthly limit is reached,** Anthropic's error becomes "The monthly question limit has been
   reached", and the free parts keep working.

**Known limits:** the daily count is kept in memory, so it restarts with the app, and reloading the page
starts a new visit. Neither can go past the US$20 stop.

## 7. How it is built

| Part | Job |
|---|---|
| `src/policy_qa/app/streamlit_app.py` | The page only. All logic is in the parts below |
| `app/limits.py` | `DailyLimit`: a thread-safe count for a day in Lagos time |
| `app/examples.py`, `data/app/examples.json` | Example questions with saved answers, checked against the index |
| `pipeline.py` | `ask` gains a version that uses an index already in memory, so the model loads once, not at every question |
| `generation/llm.py` | Recognises Anthropic's "usage limits" error |
| `data/index/` | Our index files are committed (about 3 MB), so the app doesn't need the PDFs. A test fails if they no longer match `sources.csv` or the settings |
| `app/requirements.txt` | Pinned to the versions in `uv.lock`, with CPU-only PyTorch. A test compares the two |

- The index and model are loaded once and shared by all visitors (`st.cache_resource`).
- `app` stays at the top layer: nothing imports it.
- Examples are built from answers already saved in `data/eval/runs/`, so they cost nothing.
- Settings: the same as measured (`claude-opus-5-5`, medium effort, 20 passages, 0.47), so the published
  scores apply to the app.

## 8. Testing

- Unit tests for the limits (last question of the day, midnight in Lagos, two visitors at once, a question
  that needed no call) and the examples.
- Page tests with Streamlit's `AppTest` and a fake model: example, new answer, not found, unverified, limit
  reached, monthly limit reached, no key, no words, over-long question. No test calls Claude.
- Security test: the key and error details never appear on the page.
- After deployment, by hand: the public link in a private window, on a phone, after the app has slept, and
  (with the owner's approval) two real questions.

## 9. Order of work

1. The trial (section 2): the memory figure decides whether to stay with this host.
2. Commit the index; `ask` with a loaded index; the usage-limit message.
3. Limits and examples.
4. The page: Ask, Explore, About.
5. Security checks, then deployment. The owner creates the workspace, limit and key.
6. README with the public link, the learning note if asked for, a fresh review, and the tag `stage-4`.

## 10. What the trial showed (2026-12-31)

The trial ran on Community Cloud: about 0.03 seconds a search, the model loaded in 22 seconds, and memory was
908 MB, then 934 MB after three searches. That is above the lowest published limit (about 690 MB) and below the
highest (2.7 GB). The host is kept; memory is measured again over many searches before launch.

## 11. For the owner to decide during the build

The page's wording and name, which examples to show, and each real paid question. Approved with this design: 15 a day
and 3 a visit, no PDF uploads, no stored questions, and committing the index to `main`.
