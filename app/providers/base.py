"""What every LLM provider must look like. The rest of the app only knows this file."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class LLMResult:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    # "end_turn" means a complete answer. "max_tokens" means it was cut off and
    # "refusal" means the model declined. Later, only complete answers are cached.
    stop_reason: str


class ProviderError(Exception):
    """An LLM call failed. `status_code` is what our API returns to the client."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


class LLMProvider(Protocol):
    name: str
    model: str

    async def complete(self, prompt: str, system: str | None = None) -> LLMResult: ...

    async def aclose(self) -> None: ...
