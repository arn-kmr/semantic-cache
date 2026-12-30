"""All settings live here. Values come from environment variables or a .env file."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, PositiveInt, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # REDIS_URL in the environment overrides redis_url, and so on.
    # extra="ignore" lets .env hold variables this class does not know about.
    # env_ignore_empty treats "ANTHROPIC_API_KEY=" as not set.
    model_config = SettingsConfigDict(
        env_file=".env", extra="ignore", env_ignore_empty=True
    )

    app_name: str = "Semantic Cache Gateway"

    redis_url: str = "redis://127.0.0.1:6380/0"
    # Fail quickly: a slow cache is worse than no cache.
    redis_timeout_seconds: float = 1.0
    # After this many failures in a row, do not use Redis for a while.
    redis_max_failures: PositiveInt = 3
    redis_pause_seconds: float = 10.0
    # How long an answer may be reused. Longer saves more, but answers get older.
    cache_ttl_seconds: PositiveInt = 3600

    # Runs locally. Changing the model makes all stored vectors useless.
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_cache_dir: str = "models"

    semantic_cache_enabled: bool = True
    # These values were chosen from data for the default models. Other models need their
    # own values, because every model scores differently.
    # With the verifier (evaluation/verifier.py): both scores must be high enough.
    semantic_threshold: float = Field(default=0.93, ge=0, le=1)
    verifier_threshold: float = Field(default=0.20, ge=0, le=1)
    # Without the verifier (evaluation/threshold.py): much stricter, to stay safe.
    semantic_strict_threshold: float = Field(default=0.975, ge=0, le=1)

    verifier_enabled: bool = True
    verifier_model: str = "cross-encoder/nli-deberta-v3-xsmall"

    # One secret key per customer (tenant), as JSON: {"acme": "key-1", "globex": "key-2"}
    # Empty means development mode: no key needed, and everybody is the tenant "default".
    api_keys: dict[str, SecretStr] = {}

    # /metrics shows business numbers and has no password. Switch it off on a public server.
    metrics_enabled: bool = True

    # The free mock is the default, so nobody spends money by accident.
    llm_provider: Literal["mock", "claude"] = "mock"
    mock_latency_seconds: float = 0.8

    claude_model: str = "claude-haiku-5-5"
    # SecretStr prints as ********** so the key cannot leak into logs.
    anthropic_api_key: SecretStr | None = None
    # The limit includes the model's hidden thinking, not only the visible answer.
    llm_max_tokens: int = 4096
    # Per attempt. The SDK retries up to 2 more times.
    llm_timeout_seconds: float = 30.0
    # For everything together, retries included. After this the user gets an error.
    llm_deadline_seconds: float = 60.0


@lru_cache
def get_settings() -> Settings:
    """Read the settings once, then reuse the same object."""
    return Settings()
