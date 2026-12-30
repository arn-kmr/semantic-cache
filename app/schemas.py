"""The shape of the data our API accepts and returns."""

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    api: Literal["up"]
    redis: Literal["up", "down"]


class SimilarityRequest(BaseModel):
    first: str = Field(min_length=1, max_length=8_000)
    second: str = Field(min_length=1, max_length=8_000)


class SimilarityResponse(BaseModel):
    similarity: float


# exact_hit: the same text was asked before. semantic_hit: a similar question was.
# miss: the LLM was called.
# unavailable: Redis was down, so the LLM was called without a cache.
# coalesced: the same question was being answered at that moment, so we shared the answer.
# bypass: this question must not use the cache, see bypass_reason.
CacheStatus = Literal[
    "exact_hit", "semantic_hit", "miss", "unavailable", "bypass", "coalesced"
]


TOPIC_PATTERN = r"^[a-z0-9_-]{1,64}$"


class ChatRequest(BaseModel):
    # Limits protect us: every input token costs money.
    prompt: str = Field(min_length=1, max_length=8_000)
    system: str | None = Field(default=None, max_length=4_000)
    # A label for a group of answers, so they can be invalidated together.
    topic: str | None = Field(default=None, pattern=TOPIC_PATTERN)
    # Send false for personal questions. The client knows its users better than we do.
    use_cache: bool = True


class Usage(BaseModel):
    """Tokens paid for by this request. Both are 0 on a cache hit."""

    input_tokens: int
    output_tokens: int


class ChatResponse(BaseModel):
    answer: str
    provider: str
    model: str
    stop_reason: str
    cache_status: CacheStatus
    bypass_reason: str | None
    # Score of the closest stored question, also on a miss. None if there was none.
    similarity: float | None
    # How sure the verifier is that both questions are the same. None if it did not run.
    verification: float | None
    usage: Usage
    cost_usd: float
    saved_usd: float
    latency_ms: float


class InvalidateResponse(BaseModel):
    tenant: str
    topic: str | None
