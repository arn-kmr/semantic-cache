"""A fake LLM: free, offline and predictable. Used for development and tests."""

import asyncio

from app.providers.base import LLMResult


def estimate_tokens(text: str) -> int:
    """Rough rule for English: about 4 characters per token."""
    return max(1, len(text) // 4)


class MockProvider:
    name = "mock"
    model = "mock"

    def __init__(self, latency_seconds: float) -> None:
        self.latency_seconds = latency_seconds

    async def complete(self, prompt: str, system: str | None = None) -> LLMResult:
        # asyncio.sleep lets other requests run while this one waits, as a real call does.
        await asyncio.sleep(self.latency_seconds)
        text = f"Mock answer to: {prompt}"
        return LLMResult(
            text=text,
            model=self.model,
            input_tokens=estimate_tokens((system or "") + prompt),
            output_tokens=estimate_tokens(text),
            stop_reason="end_turn",
        )

    async def aclose(self) -> None:
        pass
