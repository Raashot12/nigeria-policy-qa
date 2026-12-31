# Stage 4 (public web app) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Ownership:**
> - Every task is **[Claude]**: the owner asked Claude to write the code and explain it.
> - Steps marked **(You decide)** or **(You do)** are the owner's: wording, examples, the Anthropic account, deployment and every paid question.

**Goal:** A public Streamlit page where anyone can ask about the 2024 to 2026 federal budget and get a checked, cited answer, without the owner ever paying more than US$20 a month.

**Architecture:**
- `src/policy_qa/app/streamlit_app.py` only draws the page. Limits, examples and text formatting are separate, tested modules beside it.
- `pipeline` gains an `AnswerEngine`: the index and search loaded once and shared by all visitors. The command line and the page answer through the same function.
- A small wrapper around the Claude client counts each question at the moment of the call, so no path can call Claude uncounted.

**Tech Stack:** Streamlit 1.69.0 (optional extra `app`), its `AppTest`, and the existing stack. Host: Streamlit Community Cloud.

**Spec:** `docs/design/2026-12-30-stage-4-web-app-design.md`

## Global Constraints

- **The five checks** pass before every merge (tests, `ruff check .`, `ruff format --check .`, `mypy src`, `lint-imports`); one branch per task, merged with `--no-ff` and pushed.
- **No test calls Claude.** Every paid question needs the owner's approval first.
- **No key** in the repo, a page, a log or the chat. The key lives only in Streamlit's Secrets box.
- **Limits:** 15 new questions a day for everyone (day in `Africa/Lagos`), 3 per visit, 300 characters a question.
- **Settings as measured:** `claude-opus-5-5`, effort `medium`, 20 passages, threshold 0.47, hybrid search, `backend="handmade"`.
- **Unverified answers are never shown;** the 3 closest passages are.
- **Nothing imports `policy_qa.app`,** and the project still installs, passes `mypy src` and passes its tests without the `app` extra (page tests use `pytest.importorskip("streamlit")`).
- **`main` is what the public sees** once deployed: every push to it updates the live app.

## Review Focus

1. **Dollar signs in an answer** ("US$75 ... US$64.90"): Streamlit turns text between two `$` into maths. The page must show them as written. → Task 4
2. **A page redraw** (changing a chart, switching tab, pressing Ask twice on the same question) must not call Claude or count again. → Task 5
3. **Two visitors taking the last question of the day** at the same moment: exactly one call. → Task 3
4. **Claude unavailable** (no key, offline, rate limited): a plain message for visitors, never `ant auth login` or a technical error, and the examples and charts still work. → Task 5
5. **A page left open past midnight in Lagos:** the next question uses the new day's count. → Task 3

---

### Task 1 [Claude]: Commit the search index

**Files:** Modify `.gitignore`, `.gitattributes`, `data/README.md`, `src/policy_qa/config.py` (the `index_dir` docstring). Add `data/index/{chunks.jsonl,ids.json,manifest.json,vectors.npy}`. Test `tests/integration/test_committed_index.py`.

- [ ] **Step 1: Write the failing tests**, using `Settings(data_dir=<repo>/data, _env_file=None)` and `FakeEmbedder(dim=384)`:
  - `test_index_files_are_tracked_by_git`: `git ls-files data/index` lists exactly the four files (not `langchain/`);
  - `test_committed_index_matches_the_library`: `load_index` succeeds, and every `doc_id` in `sources.csv` has at least one passage.
- [ ] **Step 2: Run** `uv run pytest tests/integration/test_committed_index.py`. Expected: the first test FAILS (no tracked files).
- [ ] **Step 3: Implement:** replace the `data/index/` ignore line with `data/index/*` and four `!` exceptions; add `*.npy binary`; `git add` the four files.
- [ ] **Step 4: Run** the tests again (PASS), then the five checks. Commit on `feat/committed-index`, merge.

---

### Task 2 [Claude]: Answer from an index already in memory, and recognise the monthly limit

**Files:** Modify `src/policy_qa/pipeline.py`, `src/policy_qa/core/exceptions.py`, `src/policy_qa/generation/llm.py`. Test `tests/integration/test_pipeline.py`, `tests/unit/generation/test_llm.py`.

**Interfaces, Produces:**
- `AnswerEngine(index: LoadedIndex, search: Retriever)`, a frozen dataclass; `load_engine(settings: Settings) -> AnswerEngine`;
- `ask_loaded(question: str, engine: AnswerEngine, llm: LLMClient) -> Answer`, with the rules and errors of `ask` (settings come from `engine.index.settings`);
- `ask(question, settings)` keeps its signature and behaviour, and now calls the two above;
- `UsageLimitError(LLMError)`.

- [ ] **Step 1: Write the failing tests:**
  - `test_ask_loaded_reuses_the_index`: two questions, with `pipeline.load_index` patched to count calls: one load;
  - `test_ask_loaded_below_threshold_makes_no_call`: status `not_found`, `llm.prompts == []`;
  - `test_ask_loaded_no_words`: `QueryError`, no call;
  - `test_monthly_limit_error`: an `anthropic.BadRequestError` (400) whose message contains `You have reached your specified` and `usage limits`, or `credit balance is too low`, gives `UsageLimitError("the monthly limit for the Claude API has been reached")`;
  - `test_other_bad_request_is_not_a_limit`: a plain `LLMError`, not a `UsageLimitError`.
- [ ] **Step 2: Run** them. Expected: FAIL (names not defined). **Step 3: Implement.** The match on the message ignores case. **Step 4: Run** them (PASS) and the whole suite: the existing `ask` tests must pass unchanged.
- [ ] **Step 5:** five checks; commit on `feat/answer-engine`; merge.

---

### Task 3 [Claude]: The question limits (`app/limits.py`)

**Files:** Create `src/policy_qa/app/limits.py`. Modify `pyproject.toml` (coverage leaves out only `*/app/streamlit_app.py`, not the whole folder). Test `tests/unit/app/test_limits.py`.

**Interfaces, Produces:**
- `DAILY_QUESTIONS = 15`, `VISIT_QUESTIONS = 3`;
- `DailyLimit(limit: int, now: Callable[[], datetime] = <now in Africa/Lagos>)` with `take() -> bool` and `left() -> int`, guarded by a `threading.Lock`;
- `VisitLimit(limit: int)` with the same two methods and no reset;
- `LimitReachedError(PolicyQAError)` with `scope: Literal["day", "visit"]`;
- `CountedLLM(llm: LLMClient, day: DailyLimit, visit: VisitLimit)`: `generate` takes one from the visit, then one from the day, then calls `llm`. When either is empty it raises `LimitReachedError` and doesn't call; a visit isn't charged when the day is empty.

- [ ] **Step 1: Write the failing tests:**
  - `test_last_question_of_the_day`: 15 `take()` are true, the 16th false, `left() == 0`;
  - `test_new_day_starts_at_midnight_in_lagos`: used up at 23:59 Lagos time, full again at 00:00 (22:59 and 23:00 UTC);
  - `test_two_visitors_one_question_left`: 20 threads and a limit of 1: exactly one true;
  - `test_counted_only_when_claude_is_called`: `ask_loaded` below the threshold leaves both counts unchanged;
  - `test_visit_limit` and `test_day_limit`: the right `scope`, the fake model not called, the visit not charged when the day is empty.
- [ ] **Step 2: Run** (FAIL). **Step 3: Implement** with `zoneinfo.ZoneInfo("Africa/Lagos")`, adding `tzdata` for Windows only (`tzdata; sys_platform == 'win32'`). **Step 4: Run** (PASS), five checks, commit on `feat/question-limits`, merge.

---

### Task 4 [Claude]: Example answers and safe text (`app/examples.py`, `app/text.py`)

**Files:** Create `src/policy_qa/app/examples.py`, `src/policy_qa/app/text.py`, `scripts/build_examples.py`, `data/app/examples.json`. Test `tests/unit/app/test_examples.py`, `tests/unit/app/test_text.py`.

**Interfaces, Produces:**
- `Example(label: str, answer: Answer)`; `load_examples(path: Path, index: LoadedIndex) -> tuple[Example, ...]`, raising `DataValidationError` if a cited passage is no longer in the index;
- `examples.json`: a list of `{"label", "question_id", "question", "text", "citations": [{"number", "chunk_id"}]}`;
- `to_markdown(text: str) -> str`: escapes `$`, `[`, `]`, `<`, `~` and backticks, so answers show as written and can't contain links or images. Bold and lists still work;
- `source_line(citation: Citation, titles, formats, urls) -> tuple[str, str, str]`: the label, the link text and the URL. Link text is `Download the PDF, then go to page N`, or `Open the web page`.

**How examples are made (free):** the script takes an answer saved in `data/eval/runs/2026-12-30-123028-dev.jsonl` or `2026-12-30-125513-test.jsonl`, repeats the search to recover the 20 passages, and runs `check_answer`. It stops unless the status is `answered` and every citation's document and page match the saved ones. All 32 answered questions in those two files were rebuilt this way while planning.

- [ ] **Step 1 (You decide):** which examples to show. Proposed, all marked correct in the evaluation:

  | Button | Saved question |
  |---|---|
  | Defence in 2026 | q09 How much is allocated to defence and security in 2026? |
  | 2026 oil price | q12 What crude oil price is the 2026 budget based on? |
  | 2026 deficit | q11 How large is the 2026 budget deficit as a share of GDP? |
  | 2026 inflation | q18 What headline inflation rate is projected for 2026? |
  | Goals of the 2026 budget | q08 What are the four objectives guiding the 2026 budget? |
  | 2025 budget deadline | q27 By what date must ministries submit their 2025 budgets online? |

- [ ] **Step 2: Write the failing tests:**
  - `test_committed_examples_load`: the real file and index; every example is `answered`, has a citation, and each quote is the passage's text;
  - `test_example_with_a_missing_passage_is_refused`;
  - `test_dollar_signs_are_not_maths`: `US$75 and US$64.90` gives `US\$75 and US\$64.90`;
  - `test_links_and_images_are_escaped`: `![x](http://a)` contains no unescaped `[`;
  - `test_source_line_pdf` (names the page) and `test_source_line_web_page`.
- [ ] **Step 3: Run** (FAIL). **Step 4: Implement,** then run the script. **Step 5: Run** (PASS), five checks, commit on `feat/app-examples`, merge.

---

### Task 5 [Claude]: The Ask page

**Files:** Create `src/policy_qa/app/streamlit_app.py`, `.streamlit/config.toml`. Modify `pyproject.toml` and `uv.lock` (extra `app = ["streamlit>=1.69.0"]`), `.github/workflows/ci.yml` (`uv sync --locked --extra langchain --extra app`), `.gitignore` (`.streamlit/secrets.toml`). Test `tests/integration/test_app_page.py`.

**Interfaces, Consumes:** `load_engine`, `ask_loaded`, `make_llm`, `UsageLimitError` (Task 2); `DailyLimit`, `VisitLimit`, `CountedLLM`, `LimitReachedError` (Task 3); `load_examples`, `to_markdown`, `source_line` (Task 4).

**How it behaves:**
- `ROOT = Path(__file__).resolve().parents[3]`, with `ROOT/src` added to `sys.path` (the host runs the file without installing the package).
- `st.cache_resource` holds the engine, the examples, the `DailyLimit` and a dictionary of at most 200 answers keyed by the question in lower case with single spaces. `st.session_state` holds the `VisitLimit` and the answer on screen. Errors are never remembered as answers.
- Questions are not logged or saved to disk.
- `config.toml`: `[client] showErrorDetails = "none"` and `[browser] gatherUsageStats = false`.

- [ ] **Step 1 (You decide):** the page's name and wording. Proposed:

  | When | Words |
  |---|---|
  | Name | Ask the Nigerian Federal Budget |
  | Not found | I couldn't find that in the documents. They cover the federal budget for 2024 to 2026, not state budgets or later years. |
  | Unverified | I couldn't write an answer that passed our checks. These are the closest passages: |
  | Visit limit | You've used your 3 new questions for this visit. The examples and charts still work. |
  | Day limit | Today's questions are used up. New ones open at midnight, Lagos time. The examples and charts still work. |
  | Monthly limit | The monthly question limit has been reached. The examples and charts still work. |
  | Claude unavailable | Answers aren't available right now. Please try again later. The examples and charts still work. |
  | Under the box | Your question is sent to Anthropic's Claude to write the answer. Please don't include personal details. |

- [ ] **Step 2: Write the failing tests** with `AppTest`, the committed index, `FakeEmbedder(dim=384)`, `FakeLLM` and the threshold set by environment variable. Clear `st.cache_resource` before each:
  - `test_example_shows_a_cited_answer_without_a_call`;
  - `test_new_question_shows_answer_and_only_cited_sources`, and the count left goes down by one;
  - `test_same_question_again_is_free` (different capitals and spaces);
  - `test_redrawing_the_page_does_not_ask_again`;
  - `test_not_found`, `test_unverified_hides_the_answer_and_shows_three_passages`;
  - `test_no_words` and `test_question_over_300_characters_is_refused`: no call;
  - `test_visit_limit_message`, `test_day_limit_message`, `test_monthly_limit_message`;
  - `test_claude_unavailable_message`: no "ant auth", "API" or "key" on the page, and an example still opens;
  - `test_key_never_appears`: with `ANTHROPIC_API_KEY` set to a made-up value and a model that raises an unexpected error containing it, the value is nowhere on the page.
- [ ] **Step 3: Run** (FAIL). **Step 4: Implement.** `main()` catches unexpected errors, logs only the error's type, and shows the "Claude unavailable" words. **Step 5: Run** (PASS).
- [ ] **Step 6: Look at it.** Run it locally without a key, take screenshots at desktop and phone width, and show the owner. Five checks, commit on `feat/app-ask-page`, merge.

---

### Task 6 [Claude]: Explore the numbers, and About

**Files:** Modify `src/policy_qa/app/streamlit_app.py`. Test `tests/integration/test_app_page.py`.

**Interfaces, Consumes:** `pipeline.load_budget_data`, `to_real_terms`, `top_n_bar(df, year, n, real=)`, `ministry_trend(df, ministry, real=)`.

- [ ] **Step 1: Write the failing tests:**
  - `test_explore_draws_both_charts`;
  - `test_inflation_switch_changes_both_charts`: `top_n_bar` and `ministry_trend` get `real=True`;
  - `test_every_year_and_ministry_draws_without_an_error`;
  - `test_about_shows_scores_and_limits`: the words "not an official government service", "Anthropic" and the repo link.
- [ ] **Step 2: Run** (FAIL). **Step 3: Implement:**
  - Explore says that the charts cover 15 sector ministries, not the whole budget, and each chart has its figures in a table for screen readers;
  - About gives the scores from the Stage 3 notes: on 22 development questions 20 were correct, on 11 test questions 10, and all 8 questions with no answer in the library were refused. It says that these sets are small and that some test questions influenced the search design.
- [ ] **Step 4: Run** (PASS); screenshots to the owner **(You decide: the About wording)**; five checks; commit on `feat/app-explore-about`; merge.

---

### Task 7 [Claude]: Ready to deploy

**Files:** Create `src/policy_qa/app/requirements.txt`, `tests/test_no_secrets.py`, `tests/unit/app/test_requirements.py`. Modify `.pre-commit-config.yaml`.

- [ ] **Step 1: Write the failing tests:**
  - `test_requirements_match_uv_lock`: each `name==version` equals the version in `uv.lock`, and each PyTorch address is in `uv.lock`;
  - `test_requirements_cover_the_project`: every main dependency except `typer`, plus `streamlit`, is listed;
  - `test_torch_for_each_python`: one PyTorch line each for Python 3.12, 3.13 and 3.14 (the trial failed without this);
  - `test_no_keys_in_tracked_files`: no `git ls-files` text file matches the patterns for Anthropic, GitHub or AWS keys or private keys; `.env` and `.streamlit/secrets.toml` aren't tracked;
  - `test_the_key_check_catches_a_planted_key`: built from pieces at run time, so the test file doesn't match itself.
- [ ] **Step 2: Run** (FAIL). **Step 3: Implement,** starting from the trial's requirements and dropping `psutil`. Add the key test as a pre-commit hook. **Step 4:** confirm it installs for Linux on all three Pythons (`uv pip compile --python-platform x86_64-manylinux_2_28 --only-binary :all:`).
- [ ] **Step 5: Measure memory locally:** 100 searches and 50 chart redraws in about a minute. If memory is still climbing at the end, find the cause and fix it before deploying.
- [ ] **Step 6:** five checks; commit on `feat/app-deploy-ready`; merge.

---

### Task 8 [Claude + owner]: Deploy and check the live app

- [ ] **Step 1 (You do), with a written guide from Claude:** in the Anthropic Console, create a workspace only for this app, set its monthly spend limit to **US$20**, then create a key in it.
- [ ] **Step 2 (You do):** on share.streamlit.io, create the app: repo `Raashot12/nigeria-policy-qa`, branch `main`, file `src/policy_qa/app/streamlit_app.py`. Paste the key into **Secrets** as `ANTHROPIC_API_KEY = "..."`, and nowhere else.
- [ ] **Step 3 [Claude], free:** open the public link in a hidden browser at desktop and phone width, not signed in. Check the examples, every source link, the charts, a question with no words and an over-long one. Search the page and its network replies for anything like a key.
- [ ] **Step 4 (You decide):** approve **two real questions, about 8 US cents**: one the library answers and one it can't.
- [ ] **Step 5:** check the app again after it has slept (12 hours without visitors).
- [ ] **Step 6 (You decide):** retire the trial: you delete its app on Streamlit; Claude removes `src/streamlit_trial/` from `main` and deletes the `trial/streamlit` and `streamlit-trial` branches.

If the live app runs out of memory, stop and return to the owner with the fallback (Hugging Face, US$9 a month).

---

### Task 9 [Claude]: README, final review and tag

- [ ] **Step 1:** README: the public link, a screenshot, how the money and the key are protected, how to run the app locally, and what it can't do.
- [ ] **Step 2:** one fresh reviewer over the whole stage (no paid calls), given this plan's Review Focus; then one fix pass, each fix with a test that failed first.
- [ ] **Step 3:** five checks, and GitHub's checks green on `main`; tag `stage-4` and push. Draft a learning note only if the owner asks.
