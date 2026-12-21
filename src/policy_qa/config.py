"""Settings, read from environment variables or a ``.env`` file.

Keeping configuration in one place (instead of scattering constants through the code) means
behaviour can change without editing code, for example ``POLICY_QA_LOG_LEVEL=DEBUG``.
See ``.env.example`` for every setting.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class Settings(BaseSettings):
    """All project settings. Each field can be overridden by ``POLICY_QA_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="POLICY_QA_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    log_level: LogLevel = "INFO"

    @field_validator("log_level", mode="before")
    @classmethod
    def _uppercase_log_level(cls, value: object) -> object:
        """Accept ``debug`` as well as ``DEBUG``; anything else unknown is rejected."""
        return value.upper() if isinstance(value, str) else value


@lru_cache
def get_settings() -> Settings:
    """Return the settings, read once and then reused (cached)."""
    return Settings()
