"""Stand-ins that let tests run without Docker or a paid LLM."""

import os

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from app.providers.base import LLMResult


class FakeRedis:
    """Keeps values in a dictionary. Set `is_up = False` to simulate an outage."""

    def __init__(self) -> None:
        self.is_up = True
        self.data: dict[str, str] = {}
        self.ttls: dict[str, int] = {}
        self.calls: list[str] = []

    def _record(self, command: str) -> None:
        self.calls.append(command)
        if not self.is_up:
            raise RedisConnectionError("Redis is down")

    async def ping(self) -> bool:
        self._record("ping")
        return True

    async def get(self, key: str) -> str | None:
        self._record("get")
        return self.data.get(key)

    async def mget(self, *keys: str) -> list[str | None]:
        self._record("mget")
        return [self.data.get(key) for key in keys]

    async def incr(self, key: str) -> None:
        self._record("incr")
        self.data[key] = str(int(self.data.get(key, "0")) + 1)

    async def set(self, key: str, value: str, px: int) -> None:
        self._record("set")
        self.data[key] = value
        self.ttls[key] = px / 1000


def redis_is_missing() -> None:
    """Skip on a laptop. In CI, a skipped test would hide a problem, so fail there."""
    message = "Redis is not running: docker compose up -d --wait"
    if os.environ.get("CI"):
        pytest.fail(message)
    pytest.skip(message)


class CountingProvider:
    """An LLM that counts its calls, so tests can prove when it was skipped."""

    name = "counting"
    model = "mock"

    def __init__(self, stop_reason: str = "end_turn") -> None:
        self.calls = 0
        self.stop_reason = stop_reason

    async def complete(self, prompt: str, system: str | None = None) -> LLMResult:
        self.calls += 1
        return LLMResult(
            text=f"answer {self.calls}",
            model=self.model,
            input_tokens=200,
            output_tokens=500,
            stop_reason=self.stop_reason,
        )
