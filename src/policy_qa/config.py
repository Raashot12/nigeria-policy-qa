"""Settings, read from environment variables or a ``.env`` file.

Keeping configuration in one place (instead of scattering constants through the code) means
behaviour can change without editing code, for example ``POLICY_QA_LOG_LEVEL=DEBUG``.
See ``.env.example`` for every setting.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
Effort = Literal["low", "medium", "high", "xhigh", "max"]
SearchMethod = Literal["semantic", "bm25", "hybrid"]
PipelineBackend = Literal["handmade", "langchain"]


class Settings(BaseSettings):
    """All project settings. Each field can be overridden by ``POLICY_QA_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="POLICY_QA_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    log_level: LogLevel = "INFO"

    # Stage 3 search. Changing any of these makes the saved index out of date.
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    # 80 words won the passage-size experiment (docs/eval/stage-3-part-1.md).
    chunk_max_words: int = Field(default=80, ge=20)  # a passage holds at most this many words
    chunk_overlap_sentences: int = Field(default=1, ge=0)  # sentences repeated between passages
    # Embed each passage together with its document's title (which names the year). It ranks the
    # right page higher for questions that name a year, but costs recall on the others, so it is
    # off by default (docs/eval/stage-3-part-1.md, section 5).
    passage_headers: bool = False

    # Which pipeline searches and answers: our own, or the LangChain version built to compare with
    # it (needs `uv sync --extra langchain`). It doesn't change our search index.
    backend: PipelineBackend = "handmade"

    # Which search hands passages to `ask` and `eval --answers`: semantic (meaning), bm25 (keywords)
    # or hybrid (both, merged). Hybrid won on the dev questions (docs/eval/hybrid-search.md).
    # It doesn't change the search index.
    search_method: SearchMethod = "hybrid"

    # Stage 3 part 2: answers. None of these change the search index.
    llm_model: str = "claude-opus-5-5"  # the Claude model that writes answers
    llm_effort: Effort = "medium"  # how hard the model thinks (more effort costs more)
    # 20 won the passage-count experiment (docs/eval/stage-3-part-2.md, section 3).
    answer_passages: int = Field(default=20, ge=1)  # passages given to the model
    # Below this similarity for the best passage, the answer is "Not found" without calling the
    # model (set from the dev questions in docs/eval/stage-3-part-2.md).
    answer_min_similarity: float = Field(default=0.47, ge=0.0, le=1.0)

    @property
    def corpus_dir(self) -> Path:
        """Where the library's ``sources.csv`` and README live (committed)."""
        return self.data_dir / "corpus"

    @property
    def raw_corpus_dir(self) -> Path:
        """Where the downloaded documents live (not committed)."""
        return self.data_dir / "raw" / "corpus"

    @property
    def index_dir(self) -> Path:
        """Where ``policy-qa index`` saves the search index (committed, for the web app)."""
        return self.data_dir / "index"

    @property
    def golden_path(self) -> Path:
        """The golden question set used by ``policy-qa eval`` (committed)."""
        return self.data_dir / "eval" / "golden_qa.jsonl"

    @property
    def not_found_path(self) -> Path:
        """Questions the library can't answer, for ``policy-qa eval --answers`` (committed)."""
        return self.data_dir / "eval" / "not_found.jsonl"

    @field_validator("log_level", mode="before")
    @classmethod
    def _uppercase_log_level(cls, value: object) -> object:
        """Accept ``debug`` as well as ``DEBUG``; anything else unknown is rejected."""
        return value.upper() if isinstance(value, str) else value


@lru_cache
def get_settings() -> Settings:
    """Return the settings, read once and then reused (cached)."""
    return Settings()
