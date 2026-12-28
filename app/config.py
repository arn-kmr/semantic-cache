"""All settings live here. Values come from environment variables or a .env file."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # REDIS_URL in the environment overrides redis_url, and so on.
    # extra="ignore" lets .env hold variables this class does not know about.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "Semantic Cache Gateway"
    redis_url: str = "redis://127.0.0.1:6380/0"
    # Fail quickly: a slow cache is worse than no cache.
    redis_timeout_seconds: float = 1.0


@lru_cache
def get_settings() -> Settings:
    """Read the settings once, then reuse the same object."""
    return Settings()
