# Foundation + Stage 1 (Text Cleaner) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Mixed ownership (from the design's working agreement):** tasks marked **[Claude]** are implemented by Claude. Tasks marked **[You]** are implemented by the project owner. For those, Claude does only the steps labelled *(Claude)*: writing the spec tests and a stub that raises `NotImplementedError`, on a task branch. The owner writes the implementation and merges once everything is green. **Claude must not write the implementation of a [You] task.**

**Goal:** A tested, CI-checked `policy_qa` package whose `policy-qa search <file> <keywords…>` and `policy-qa stats <file>` commands clean any plain-text policy document, split it into sentences, and print the matching sentences with an explanation of why they matched.

**Architecture:** One `src/`-layout package with layered subpackages (`core` → components → `pipeline` → `cli`), enforced by import-linter. Stage 1 fills `core`, `ingest/text_loader`, `text/{cleaning,sentences,stats}`, `retrieval/keyword`, a thin `pipeline`, and the CLI. All other subpackages exist as empty placeholders so the full structure is visible from day one.

**Tech Stack:** Python 3.12, uv, Typer, pydantic-settings, pytest + pytest-cov, ruff, mypy, import-linter, pre-commit, GitHub Actions.

**Spec:** `docs/design/2026-12-01-architecture-design.md`

## Global Constraints

- `requires-python = ">=3.12"`; dependencies managed only through `uv` (`uv add`, `uv.lock` committed).
- `src/` layout, package name `policy_qa`, distribution name `policy-qa`, console script `policy-qa`.
- Dependency rule: `core` imports nothing internal; components never import `pipeline`, `cli` or `app`. Enforced by `lint-imports`.
- Core data types are frozen `dataclasses`; interfaces are `typing.Protocol` with `@runtime_checkable`.
- mypy: `disallow_untyped_defs = true` on `src/`; `strict = true` for `policy_qa.core.*` only.
- ruff: line length 100; rule sets `E, F, I, B, UP, SIM, N`.
- Unit tests use no network and only tiny fixtures; use `pathlib.Path` everywhere (Windows).
- No LangChain/LlamaIndex in Stage 1 (the Stage 3b comparison only).
- Every public function has a docstring explaining *why*, not just *what*.
- `main` is always green: each task is done on a branch `feat/<task-slug>` and merged only when `uv run pytest`, `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy src` and `uv run lint-imports` all pass.
- Claude's commits end with the trailer `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **A text file saved from Word/Notepad on Windows in cp1252** (curly quotes `“ ”`) must load, not crash with `UnicodeDecodeError`. → test in Task 3.
2. **A UTF-8 file with a BOM** (Notepad's default) must not start with an invisible `\ufeff` that breaks the first word's matching. → test in Task 3.
3. **A keyword typed with different case or trailing punctuation** (`EDUCATION`, `education,`) must still match. → test in Task 7.
4. **A keyword that appears nowhere** must print a friendly `No matches for: …` and exit 0, not show an empty screen or a traceback. → test in Task 8.
5. **An empty or whitespace-only file** must give a clear error message and exit code 1, not a traceback. → tests in Tasks 3 and 8.

Known limitation (by design, solved in Stage 3 by semantic search): matching is whole-word and exact, so `subsidy` does not match `subsidies`. The `search` help text says so.

---

## File Map

| File | Owner | Responsibility |
|---|---|---|
| `pyproject.toml`, `uv.lock`, `.gitignore`, `.env.example`, `.pre-commit-config.yaml`, `.github/workflows/ci.yml`, `README.md` | Claude | Project, tooling, CI |
| `data/README.md`, `docs/decisions/ADR-001-one-package-swappable-parts.md`, `docs/learning-notes/.gitkeep` | Claude | Data provenance, decision record |
| `src/policy_qa/__init__.py` | Claude | `__version__` |
| `src/policy_qa/{ingest,text,analysis,retrieval,generation,integrations,evaluation,app}/__init__.py` | Claude | Placeholders with a one-line docstring naming their stage |
| `src/policy_qa/core/models.py` | Claude | `Page`, `Document`, `Chunk`, `SearchHit` |
| `src/policy_qa/core/interfaces.py` | Claude | `Loader`, `Retriever` protocols |
| `src/policy_qa/core/exceptions.py` | Claude | `PolicyQAError`, `DocumentLoadError` |
| `src/policy_qa/config.py`, `src/policy_qa/logging_setup.py` | Claude | Settings, logging |
| `src/policy_qa/ingest/text_loader.py` | **You** | `TextLoader` |
| `src/policy_qa/text/cleaning.py` | **You** | `clean_text` |
| `src/policy_qa/text/sentences.py` | **You** | `split_sentences` |
| `src/policy_qa/text/stats.py` | **You** | `tokenize`, `count_words`, `word_frequencies`, `STOPWORDS` |
| `src/policy_qa/retrieval/keyword.py` | **You** | `KeywordRetriever` |
| `src/policy_qa/pipeline.py` | Claude | `prepare_chunks`, `keyword_search` |
| `src/policy_qa/cli.py` | Claude | `stats`, `search` commands |
| `tests/conftest.py`, `tests/fixtures/budget_speech_sample.txt` | Claude | Shared fixtures |
| `tests/unit/...` (mirrors `src/policy_qa/`), `tests/integration/test_cli.py` | Claude in Stage 1 | Spec tests |
| `docs/learning-notes/stage-1.md` | **You** | What you learned |

---

### Task 1 [Claude]: Project scaffold, tooling and CI

**Files:**
- Create: everything in the File Map rows marked "Project, tooling, CI", "Data provenance", `__version__`, and the placeholders
- Test: `tests/test_smoke.py`

**Interfaces:**
- Produces: importable `policy_qa` with `__version__ = "0.1.0"`; the commands `uv run pytest | ruff | mypy | lint-imports` all work.

- [ ] **Step 1: Check git identity.** Run `git config --global user.name` and `git config --global user.email`. If either is empty, stop and ask the owner to set them. Never invent values.
- [ ] **Step 2: Initialise.** In `C:\Users\HP\Desktop\MLGovProject`: `git init -b main`, then `uv init --package --name policy-qa --python 3.12 .`. Remove any generated sample code that conflicts with the File Map. Create all placeholder subpackages, `tests/unit/`, `tests/integration/`, `tests/fixtures/`, `notebooks/`, `data/raw/`, `data/processed/`, `data/eval/`, `docs/decisions/`, `docs/learning-notes/`, `deploy/` (use `.gitkeep` in empty dirs). Also create placeholder modules so every import-linter layer exists from day one: `src/policy_qa/pipeline.py` (docstring only) and `src/policy_qa/cli.py` containing only `app = typer.Typer(help="Policy & Budget Q&A Assistant")`.
- [ ] **Step 3: Dependencies.** `uv add typer pydantic-settings` and `uv add --dev pytest pytest-cov ruff mypy import-linter pre-commit`.
- [ ] **Step 4: Tool config in `pyproject.toml`.** Exact values:

```toml
[project.scripts]
policy-qa = "policy_qa.cli:app"

[tool.ruff]
line-length = 100
src = ["src", "tests"]
[tool.ruff.lint]
select = ["E", "F", "I", "B", "UP", "SIM", "N"]

[tool.mypy]
python_version = "3.12"
disallow_untyped_defs = true
warn_unused_ignores = true
[[tool.mypy.overrides]]
module = "policy_qa.core.*"
strict = true

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra --strict-markers"
markers = ["slow: needs real models or large files (run with -m slow)"]

[tool.coverage.run]
source = ["policy_qa"]
omit = ["*/app/*", "*/integrations/*"]
[tool.coverage.report]
fail_under = 85
show_missing = true

[tool.importlinter]
root_package = "policy_qa"
[[tool.importlinter.contracts]]
name = "Layered architecture (design §6.1)"
type = "layers"
layers = [
    "policy_qa.cli | policy_qa.app",
    "policy_qa.evaluation",
    "policy_qa.pipeline",
    "policy_qa.ingest : policy_qa.text : policy_qa.analysis : policy_qa.retrieval : policy_qa.generation : policy_qa.integrations",
    "policy_qa.core",
]
```

- [ ] **Step 5: Supporting files.** `.gitignore` (Python, `.venv/`, `.env`, `data/raw/*`, `data/processed/*` but keep `.gitkeep`, `.coverage`, `.ipynb_checkpoints/`); `.env.example` with `POLICY_QA_LOG_LEVEL=INFO` and `POLICY_QA_DATA_DIR=data`; `.pre-commit-config.yaml` with the `ruff` and `ruff-format` hooks from `astral-sh/ruff-pre-commit`; `README.md` (one-paragraph pitch, quickstart `uv sync` / `uv run policy-qa --help`, links to the design and the plans); `data/README.md` (a table: dataset, source URL, date fetched, licence, used in stage); `docs/decisions/ADR-001-one-package-swappable-parts.md` (context, decision, consequences, from design §4).
- [ ] **Step 6: CI.** `.github/workflows/ci.yml`: on `push` and `pull_request`, `ubuntu-latest` + `windows-latest`, steps `actions/checkout@v4`, `astral-sh/setup-uv@v6`, `uv sync --locked`, then `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy src`, `uv run lint-imports`, `uv run pytest --cov=policy_qa --cov-report=term-missing`.
- [ ] **Step 7: Write the smoke test** `tests/test_smoke.py`:

```python
import policy_qa

def test_package_imports_and_has_version() -> None:
    assert policy_qa.__version__ == "0.1.0"
```

- [ ] **Step 8: Verify.** Run all five checks from Global Constraints (run pytest with `--no-cov` or without `--cov` here, since the 85 % coverage gate only becomes meaningful once real code exists). Expected: 1 test passes, ruff/mypy clean, `lint-imports` reports `Contracts: 1 kept, 0 broken`.
- [ ] **Step 9: Commit** on `main` (initial commit): `chore: scaffold policy-qa project, tooling and CI`.

---

### Task 2 [Claude]: Core types, interfaces, exceptions, config, logging

**Files:**
- Create: `src/policy_qa/core/{__init__,models,interfaces,exceptions}.py`, `src/policy_qa/config.py`, `src/policy_qa/logging_setup.py`
- Test: `tests/unit/core/test_models.py`, `tests/unit/core/test_interfaces.py`, `tests/unit/test_config.py`

**Interfaces (Produces, used by every later task):**
```python
@dataclass(frozen=True)
class Page:      number: int; text: str
@dataclass(frozen=True)
class Document:  doc_id: str; source: str; text: str
                 pages: tuple[Page, ...] = (); metadata: Mapping[str, str] = field(default_factory=dict)
@dataclass(frozen=True)
class Chunk:     chunk_id: str; doc_id: str; text: str; start_char: int; end_char: int; page: int | None = None
                 # __post_init__: ValueError if start_char < 0 or end_char < start_char
@dataclass(frozen=True)
class SearchHit: chunk: Chunk; score: float; explanation: str

@runtime_checkable
class Loader(Protocol):    def load(self, path: Path) -> Document: ...
@runtime_checkable
class Retriever(Protocol): def index(self, chunks: Sequence[Chunk]) -> None: ...
                           def search(self, query: str, k: int = 5) -> list[SearchHit]: ...

class PolicyQAError(Exception)            # base for all project errors
class DocumentLoadError(PolicyQAError)    # file missing, unreadable or empty

class Settings(BaseSettings):  # env_prefix="POLICY_QA_", env_file=".env"
    data_dir: Path = Path("data"); log_level: str = "INFO"
def get_settings() -> Settings          # functools.lru_cache
def configure_logging(level: str = "INFO") -> None   # stdlib logging, format "%(levelname)s %(name)s: %(message)s"
```

- [ ] **Step 1: Write the failing tests.**

```python
# tests/unit/core/test_models.py
def test_chunk_is_immutable():
    c = Chunk(chunk_id="d:s0", doc_id="d", text="Hi.", start_char=0, end_char=3)
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.text = "changed"  # type: ignore[misc]

def test_chunk_rejects_end_before_start():
    with pytest.raises(ValueError):
        Chunk(chunk_id="d:s0", doc_id="d", text="x", start_char=5, end_char=2)

def test_document_defaults():
    d = Document(doc_id="d", source="d.txt", text="t")
    assert d.pages == () and dict(d.metadata) == {}

# tests/unit/core/test_interfaces.py
def test_any_class_with_the_right_methods_is_a_retriever():
    class Dummy:
        def index(self, chunks): ...
        def search(self, query, k=5): return []
    assert isinstance(Dummy(), Retriever)
    assert not isinstance(object(), Retriever)

# tests/unit/test_config.py
def test_settings_read_environment(monkeypatch):
    monkeypatch.setenv("POLICY_QA_LOG_LEVEL", "DEBUG")
    assert Settings().log_level == "DEBUG"
```

- [ ] **Step 2: Run** `uv run pytest tests/unit -v`. Expected: FAIL (ImportError).
- [ ] **Step 3: Implement** the Interfaces block above. Docstrings explain *why* each type exists (for example, `Chunk` offsets make every search result traceable to its exact position).
- [ ] **Step 4: Run** all five checks. Expected: all pass.
- [ ] **Step 5: Commit** on `feat/core`, merge to `main`: `feat(core): add data types, interfaces, errors, config and logging`.

---

### Task 3 [You]: `TextLoader`

**Files:**
- Create: `src/policy_qa/ingest/text_loader.py`, `tests/conftest.py`, `tests/fixtures/budget_speech_sample.txt`
- Test: `tests/unit/ingest/test_text_loader.py`

**Interfaces:**
- Consumes: `Document`, `Page`, `Loader`, `DocumentLoadError` (Task 2).
- Produces: `class TextLoader` with `load(self, path: Path) -> Document`; `doc_id = path.stem`, `source = str(path)`, `text` = file text unchanged apart from decoding, `pages = (Page(number=1, text=text),)`.

- [ ] **Step 1 (Claude): Create branch `feat/text-loader`, the fixture and the shared conftest.** `tests/fixtures/budget_speech_sample.txt` contains exactly:

```text
BUDGET SPEECH 2026

Hon. Speaker, distinguished members, I present the 2026 Appropriation Bill.

Our total budget is N3.5 trillion. Education receives the largest share of capital
spending, while healthcare infra-
structure receives N450 billion.

                                   2

Inflation remains our biggest challenge.    We will reduce the fuel subsidy gradually.
Education and inflation are linked: when prices rise, school fees rise.
```

`tests/conftest.py` provides a `sample_speech_path` fixture returning that path.

- [ ] **Step 2 (Claude): Write the spec tests and a stub** (`load` raises `NotImplementedError`):

```python
def test_loads_utf8_file(tmp_path):
    p = tmp_path / "speech.txt"; p.write_text("Education matters.", encoding="utf-8")
    doc = TextLoader().load(p)
    assert doc.doc_id == "speech" and doc.source == str(p)
    assert doc.text == "Education matters."
    assert doc.pages == (Page(number=1, text="Education matters."),)

def test_strips_utf8_bom(tmp_path):                       # Review Focus 2
    p = tmp_path / "bom.txt"; p.write_bytes(b"\xef\xbb\xbfHello")
    assert TextLoader().load(p).text == "Hello"

def test_falls_back_to_cp1252(tmp_path):                  # Review Focus 1
    p = tmp_path / "word.txt"; p.write_bytes("\u201cEducation\u201d".encode("cp1252"))
    assert TextLoader().load(p).text == "\u201cEducation\u201d"

def test_missing_file_raises(tmp_path):
    with pytest.raises(DocumentLoadError, match="not found"):
        TextLoader().load(tmp_path / "nope.txt")

def test_empty_file_raises(tmp_path):                     # Review Focus 5
    p = tmp_path / "empty.txt"; p.write_text("   \n", encoding="utf-8")
    with pytest.raises(DocumentLoadError, match="empty"):
        TextLoader().load(p)

def test_loads_the_sample_speech(sample_speech_path):
    assert "Appropriation Bill" in TextLoader().load(sample_speech_path).text

def test_is_a_loader():
    assert isinstance(TextLoader(), Loader)
```

- [ ] **Step 3: Run** `uv run pytest tests/unit/ingest -v`. Expected: 7 FAIL with `NotImplementedError`. Claude commits: `test(ingest): spec for TextLoader`.
- [ ] **Step 4 (You): Implement `TextLoader.load`.** Hint: try `encoding="utf-8-sig"` first (this also strips a BOM), and on `UnicodeDecodeError` retry with `"cp1252"`.
- [ ] **Step 5: Run** all five checks. Expected: all pass.
- [ ] **Step 6 (You): Commit** `feat(ingest): add TextLoader` and merge `feat/text-loader` into `main`.

---

### Task 4 [You]: `clean_text`

**Files:** Create `src/policy_qa/text/cleaning.py` · Test `tests/unit/text/test_cleaning.py`

**Interfaces:** Produces `clean_text(text: str) -> str`. It keeps case and punctuation (lowercasing happens only in `tokenize`, so results still display nicely).

**Rules, applied in this order:** (1) `\r\n` and `\r` → `\n`; (2) join a hyphenated line break only when the next line starts with a lowercase letter (`infra-\nstructure` → `infrastructure`); (3) remove lines that contain only a page number, optionally preceded by `Page` (`  2  `, `Page 3`), case-insensitive; (4) collapse runs of spaces/tabs to one space; (5) strip each line; (6) collapse 3+ newlines to exactly 2; (7) strip the whole text.

- [ ] **Step 1 (Claude): Branch `feat/text-cleaning`; spec tests + stub.**

```python
@pytest.mark.parametrize("raw, expected", [
    ("a\r\nb", "a\nb"),
    ("too    many\tspaces", "too many spaces"),
    ("healthcare infra-\nstructure", "healthcare infrastructure"),
    ("2025-\nBudget", "2025-\nBudget"),                     # uppercase next line: not joined
    ("End of page.\n\n   2   \n\nNext page.", "End of page.\n\nNext page."),
    ("Intro\nPage 3\nBody", "Intro\nBody"),
    ("a\n\n\n\nb", "a\n\nb"),
    ("  a  \n  b ", "a\nb"),
    ("Hon. Speaker, N3.5 trillion!", "Hon. Speaker, N3.5 trillion!"),
])
def test_clean_text_rules(raw, expected):
    assert clean_text(raw) == expected

def test_clean_text_is_idempotent(sample_speech_path):
    raw = sample_speech_path.read_text(encoding="utf-8")
    once = clean_text(raw)
    assert clean_text(once) == once
    assert "infrastructure" in once and "\n2\n" not in once
```

- [ ] **Step 2: Run** `uv run pytest tests/unit/text/test_cleaning.py -v`. Expected: FAIL. Claude commits `test(text): spec for clean_text`.
- [ ] **Step 3 (You): Implement** `clean_text` with the `re` module, one small, commented step per rule.
- [ ] **Step 4: Run** all five checks. Expected: pass.
- [ ] **Step 5 (You): Commit** `feat(text): add clean_text` and merge.

---

### Task 5 [You]: `split_sentences`

**Files:** Create `src/policy_qa/text/sentences.py` · Test `tests/unit/text/test_sentences.py`

**Interfaces:**
- Consumes: `Chunk` (Task 2).
- Produces: `split_sentences(text: str, doc_id: str) -> list[Chunk]`, plus the module constant `ABBREVIATIONS: frozenset[str]` containing at least `{"mr", "mrs", "ms", "dr", "hon", "no", "vs", "etc", "e.g", "i.e"}`. Chunk ids are `f"{doc_id}:s{i}"`, numbered from 0. `text[c.start_char:c.end_char] == c.text`, with no leading or trailing whitespace. A sentence ends at `.`, `!` or `?` followed by whitespace, unless the word before the `.` is an abbreviation or the `.` sits between digits. A blank line (`\n\n`) also ends a sentence, so headings become their own chunk. A single `\n` does not.

- [ ] **Step 1 (Claude): Branch `feat/sentences`; spec tests + stub.**

```python
def texts(chunks): return [c.text for c in chunks]

def test_basic_split():
    assert texts(split_sentences("First one. Second one! Third?", "d")) == \
        ["First one.", "Second one!", "Third?"]

def test_ids_and_doc_id():
    cs = split_sentences("A b. C d.", "speech")
    assert [c.chunk_id for c in cs] == ["speech:s0", "speech:s1"]
    assert {c.doc_id for c in cs} == {"speech"}

def test_offsets_point_back_into_the_text():
    text = "  Hon. Speaker, I thank you.  Dr. Okafor agrees.\n\nNext."
    for c in split_sentences(text, "d"):
        assert text[c.start_char:c.end_char] == c.text

def test_abbreviations_do_not_end_sentences():
    assert len(split_sentences("Hon. Speaker, I thank you. Dr. Okafor agrees.", "d")) == 2

def test_decimals_do_not_end_sentences():
    assert texts(split_sentences("We allocate N3.5 trillion. Education gets more.", "d")) == \
        ["We allocate N3.5 trillion.", "Education gets more."]

def test_blank_line_ends_a_sentence():
    assert texts(split_sentences("Budget Highlights\n\nWe will invest.", "d")) == \
        ["Budget Highlights", "We will invest."]

def test_single_newline_does_not_split():
    assert texts(split_sentences("We will\ninvest more.", "d")) == ["We will\ninvest more."]

def test_empty_text():
    assert split_sentences("", "d") == [] and split_sentences("  \n ", "d") == []
```

- [ ] **Step 2: Run**, expect FAIL; Claude commits `test(text): spec for split_sentences`.
- [ ] **Step 3 (You): Implement.** Approach: walk the candidate boundaries from `re.finditer(r"[.!?](?=\s)|\n\s*\n", text)`, skip abbreviation and decimal cases, and build each `Chunk` from the stripped span, keeping the original offsets.
- [ ] **Step 4: Run** all five checks; pass.
- [ ] **Step 5 (You): Commit** `feat(text): add split_sentences` and merge.

---

### Task 6 [You]: Word statistics

**Files:** Create `src/policy_qa/text/stats.py` · Test `tests/unit/text/test_stats.py`

**Interfaces (Produces, used by Tasks 7 and 8):**
```python
STOPWORDS: frozenset[str]                       # your list; must include the, and, of, a, to, in
def tokenize(text: str) -> list[str]            # lowercase; tokens match r"[a-z0-9]+(?:['.\-][a-z0-9]+)*"
def count_words(text: str) -> int               # len(tokenize(text))
def word_frequencies(text: str, *, remove_stopwords: bool = True,
                     top_n: int | None = None) -> list[tuple[str, int]]
                                                # sorted by count desc, then word asc
```

- [ ] **Step 1 (Claude): Branch `feat/stats`; spec tests + stub.**

```python
def test_tokenize_lowercases_and_drops_punctuation():
    assert tokenize("Education, EDUCATION and education's future!") == \
        ["education", "education", "and", "education's", "future"]

def test_tokenize_keeps_numbers_and_hyphenated_words():
    assert tokenize("N3.5 trillion for state-owned firms in 2026.") == \
        ["n3.5", "trillion", "for", "state-owned", "firms", "in", "2026"]

def test_count_words():
    assert count_words("The budget, the plan.") == 4

def test_frequencies_without_stopwords():
    assert word_frequencies("the budget and the budget plan") == [("budget", 2), ("plan", 1)]

def test_frequencies_with_stopwords_sorted_by_count_then_word():
    assert word_frequencies("the budget and the budget plan", remove_stopwords=False) == \
        [("budget", 2), ("the", 2), ("and", 1), ("plan", 1)]

def test_top_n():
    assert word_frequencies("the budget and the budget plan", top_n=1) == [("budget", 2)]

def test_stopwords_minimum():
    assert {"the", "and", "of", "a", "to", "in"} <= STOPWORDS

def test_empty():
    assert tokenize("") == [] and word_frequencies("") == []
```

- [ ] **Step 2: Run**, expect FAIL; Claude commits `test(text): spec for word statistics`.
- [ ] **Step 3 (You): Implement.** Use `re.findall` and `collections.Counter`; sort with `key=lambda kv: (-kv[1], kv[0])`.
- [ ] **Step 4: Run** all five checks; pass.
- [ ] **Step 5 (You): Commit** `feat(text): add tokenize and word frequencies` and merge.

---

### Task 7 [You]: `KeywordRetriever`

**Files:** Create `src/policy_qa/retrieval/keyword.py` · Test `tests/unit/retrieval/test_keyword.py`

**Interfaces:**
- Consumes: `Chunk`, `SearchHit`, `Retriever` (Task 2); `tokenize` (Task 6).
- Produces: `class KeywordRetriever` with `index(self, chunks: Sequence[Chunk]) -> None` and `search(self, query: str, k: int = 5) -> list[SearchHit]`.
- **Scoring:** query terms = `tokenize(query)` with duplicates removed (order kept). A chunk matches if any term equals one of its tokens (whole-word, case-insensitive). `score = matched distinct terms / distinct query terms`. Ranking: score descending, then total occurrences of matched terms descending, then original index order. `explanation = "matched: " + ", ".join(matched terms in query order)`. `ValueError` if the query has no tokens or `k < 1`. Searching before `index` returns `[]`. Calling `index` again replaces the previous chunks.

- [ ] **Step 1 (Claude): Branch `feat/keyword-retriever`; spec tests + stub.**

```python
def make_chunks(*sentences):
    return [Chunk(chunk_id=f"d:s{i}", doc_id="d", text=s, start_char=0, end_char=len(s))
            for i, s in enumerate(sentences)]

@pytest.fixture
def retriever():
    r = KeywordRetriever()
    r.index(make_chunks("We fund education.", "Inflation is falling.",
                        "Education and inflation both matter.", "Educational reforms."))
    return r

def hit_texts(hits): return [h.chunk.text for h in hits]

def test_single_term(retriever):
    assert hit_texts(retriever.search("inflation")) == \
        ["Inflation is falling.", "Education and inflation both matter."]

def test_full_matches_rank_first(retriever):
    hits = retriever.search("education inflation")
    assert hits[0].chunk.text == "Education and inflation both matter." and hits[0].score == 1.0
    assert all(h.score == 0.5 for h in hits[1:])

def test_case_and_punctuation_in_query(retriever):        # Review Focus 3
    assert hit_texts(retriever.search("EDUCATION,")) == \
        ["We fund education.", "Education and inflation both matter."]

def test_whole_word_only(retriever):
    assert "Educational reforms." not in hit_texts(retriever.search("education"))

def test_explanation(retriever):
    assert retriever.search("inflation education")[0].explanation == "matched: inflation, education"

def test_no_match_and_k(retriever):
    assert retriever.search("spaceship") == []
    assert len(retriever.search("education", k=1)) == 1

def test_invalid_input(retriever):
    with pytest.raises(ValueError): retriever.search(" ,, ")
    with pytest.raises(ValueError): retriever.search("education", k=0)

def test_search_before_index():
    assert KeywordRetriever().search("education") == []

def test_is_a_retriever():
    assert isinstance(KeywordRetriever(), Retriever)
```

- [ ] **Step 2: Run**, expect FAIL; Claude commits `test(retrieval): spec for KeywordRetriever`.
- [ ] **Step 3 (You): Implement.** Tip: in `index`, store each chunk's token list once, so `search` doesn't re-tokenize every time.
- [ ] **Step 4: Run** all five checks; pass.
- [ ] **Step 5 (You): Commit** `feat(retrieval): add KeywordRetriever` and merge.

---

### Task 8 [Claude]: Pipeline and CLI

**Files:**
- Modify: `src/policy_qa/pipeline.py`, `src/policy_qa/cli.py` (placeholders from Task 1)
- Test: `tests/integration/test_pipeline.py`, `tests/integration/test_cli.py`

**Interfaces:**
- Consumes: everything from Tasks 2–7.
- Produces:
  - `prepare_chunks(document: Document) -> list[Chunk]` = `split_sentences(clean_text(document.text), document.doc_id)`. Offsets refer to the *cleaned* text, as the docstring states.
  - `keyword_search(document: Document, query: str, k: int = 5) -> list[SearchHit]`
  - Typer `app` with:
    - `policy-qa stats FILE [--top 20]`, which prints `Total words: N`, `Unique words: N`, then a ranked `word  count` table.
    - `policy-qa search FILE KEYWORD... [--k 10]`, which prints one block per hit: `#rank [chunk_id] score=0.50 (matched: …)` followed by the sentence, or `No matches for: <keywords>` (exit 0).
  - `DocumentLoadError` and `ValueError` are printed as `Error: <message>` with exit code 1, never a traceback. The `search` help text mentions that matching is whole-word and exact.

- [ ] **Step 1: Write the failing tests** (Typer `CliRunner`, `sample_speech_path`):

```python
def test_search_finds_inflation(sample_speech_path):
    r = runner.invoke(app, ["search", str(sample_speech_path), "inflation"])
    assert r.exit_code == 0 and "Inflation remains our biggest challenge." in r.output
    assert "matched: inflation" in r.output

def test_search_no_match(sample_speech_path):                    # Review Focus 4
    r = runner.invoke(app, ["search", str(sample_speech_path), "spaceship"])
    assert r.exit_code == 0 and "No matches for: spaceship" in r.output

def test_missing_file(tmp_path):
    r = runner.invoke(app, ["search", str(tmp_path / "x.txt"), "budget"])
    assert r.exit_code == 1 and "not found" in r.output and "Traceback" not in r.output

def test_empty_file(tmp_path):                                   # Review Focus 5
    p = tmp_path / "e.txt"; p.write_text(" ", encoding="utf-8")
    r = runner.invoke(app, ["stats", str(p)])
    assert r.exit_code == 1 and "empty" in r.output

def test_stats(sample_speech_path):
    r = runner.invoke(app, ["stats", str(sample_speech_path), "--top", "5"])
    assert r.exit_code == 0 and "Total words:" in r.output and "education" in r.output

# tests/integration/test_pipeline.py
def test_hits_point_into_the_cleaned_text(sample_speech_path):
    doc = TextLoader().load(sample_speech_path)
    cleaned = clean_text(doc.text)
    hits = keyword_search(doc, "education healthcare", k=5)
    assert hits and all(cleaned[h.chunk.start_char:h.chunk.end_char] == h.chunk.text for h in hits)
    assert any("infrastructure" in h.chunk.text for h in hits)   # hyphen repair worked end-to-end
```

- [ ] **Step 2: Run** `uv run pytest tests/integration -v`. Expected: FAIL (ImportError).
- [ ] **Step 3: Implement** `pipeline.py` and `cli.py`. The CLI only parses arguments, calls `pipeline`/`stats`, and formats output; no logic lives in it. Call `configure_logging(get_settings().log_level)` in the Typer callback.
- [ ] **Step 4: Run** all five checks plus `uv run policy-qa search tests/fixtures/budget_speech_sample.txt inflation subsidy`. Expected: all green, and the command prints 3 hits, each with `score=0.50` (two sentences about inflation, one about the subsidy).
- [ ] **Step 5: Commit** on `feat/cli`, merge: `feat(cli): add stats and search commands over the keyword pipeline`.

---

### Task 9 [You, Claude assists]: Stage 1 wrap-up

**Files:** Modify `data/README.md`, `README.md` · Create `docs/learning-notes/stage-1.md`

- [ ] **Step 1 (You):** Download a real Nigerian federal budget speech (for example from the Budget Office of the Federation website), save it as plain text in `data/raw/`, and add its row to `data/README.md` (source URL, date fetched, licence).
- [ ] **Step 2: Demo.** Run `uv run policy-qa stats data/raw/<file>.txt --top 15` and `uv run policy-qa search data/raw/<file>.txt education inflation subsidy`. Expected: a sensible top-words list and matching sentences. If the real text reveals a cleaning problem (odd headers, for example), add a test case to Task 4's tests first, then fix it.
- [ ] **Step 3 (You):** Write `docs/learning-notes/stage-1.md`: what each module does in your own words, what was hard, and one thing you'd do differently.
- [ ] **Step 4 (Claude):** Add a "Stage 1 demo" section to `README.md` with the two commands and sample output.
- [ ] **Step 5 (You):** Create a public GitHub repo, `git remote add origin …`, push `main`, confirm CI is green on GitHub, then `git tag stage-1` and `git push --tags`.
