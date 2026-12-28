"""The shape of the data our API accepts and returns."""

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    api: Literal["up"]
    redis: Literal["up", "down"]


class ChatRequest(BaseModel):
    # Limits protect us: every input token costs money.
    prompt: str = Field(min_length=1, max_length=8_000)
    system: str | None = Field(default=None, max_length=4_000)


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int


class ChatResponse(BaseModel):
    answer: str
    provider: str
    model: str
    stop_reason: str
    usage: Usage
    cost_usd: float
    latency_ms: float
