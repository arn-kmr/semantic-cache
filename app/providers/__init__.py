"""Choose the LLM provider from the settings."""

import anthropic

from app.config import Settings
from app.metrics.cost import PRICES
from app.providers.base import LLMProvider
from app.providers.claude import ClaudeProvider
from app.providers.mock import MockProvider


def create_provider(settings: Settings) -> LLMProvider:
    if settings.llm_provider == "mock":
        return MockProvider(settings.mock_latency_seconds)

    if settings.claude_model not in PRICES:
        # Fail at startup instead of silently reporting a wrong cost later.
        raise ValueError(
            f"Add a price for {settings.claude_model!r} in app/metrics/cost.py"
        )

    key = settings.anthropic_api_key
    client = anthropic.AsyncAnthropic(
        # None lets the SDK look for credentials itself.
        api_key=key.get_secret_value() if key else None,
        timeout=settings.llm_timeout_seconds,
    )
    if not (client.api_key or client.auth_token or client.credentials):
        # Without this check, every request would fail later with a confusing error.
        raise ValueError(
            "LLM_PROVIDER is claude but no credentials were found. See .env.example"
        )
    return ClaudeProvider(client, settings.claude_model, settings.llm_max_tokens)
