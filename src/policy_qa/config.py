"""Settings, read from environment variables or a ``.env`` file.

Keeping configuration in one place (instead of scattering constants through the code) means
behaviour can change without editing code, for example ``POLICY_QA_LOG_LEVEL=DEBUG``.
See ``.env.example`` for every setting.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All project settings. Each field can be overridden by ``POLICY_QA_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="POLICY_QA_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    """Return the settings, read once and then reused (cached)."""
    return Settings()
