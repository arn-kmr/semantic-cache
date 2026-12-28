"""The main flow: look in the cache, call the LLM if needed, save the answer."""

import logging
import time

from app.cache.exact import CachedAnswer, CacheUnavailable, ExactCache, make_key
from app.metrics.cost import calculate_cost
from app.providers.base import LLMProvider, LLMResult
from app.schemas import CacheStatus, ChatRequest, ChatResponse, Usage

logger = logging.getLogger("uvicorn.error")


def is_cacheable(result: LLMResult) -> bool:
    """Only complete answers. Never repeat a cut-off or refused answer to everyone."""
    return result.stop_reason == "end_turn" and bool(result.text.strip())


async def answer(
    request: ChatRequest, provider: LLMProvider, cache: ExactCache
) -> ChatResponse:
    # perf_counter only moves forward. time.time() can jump if the clock is adjusted.
    started = time.perf_counter()
    key = make_key(request.prompt, provider.model, request.system)

    status: CacheStatus = "miss"
    cached = None
    try:
        cached = await cache.get(key)
    except CacheUnavailable as error:
        # Fail open: a broken cache must not stop users from getting an answer.
        logger.warning("Cache read failed, calling the LLM: %s", error)
        status = "unavailable"

    if cached:
        saved = calculate_cost(cached.model, cached.input_tokens, cached.output_tokens)
        return build_response(
            started,
            provider,
            cached,
            "exact_hit",
            Usage(input_tokens=0, output_tokens=0),
            0,
            saved,
        )

    result = await provider.complete(request.prompt, request.system)
    fresh = CachedAnswer(
        text=result.text,
        model=result.model,
        stop_reason=result.stop_reason,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
    )

    # If the read failed, skip the write: it would only wait for another timeout.
    if status == "miss" and is_cacheable(result):
        try:
            await cache.set(key, fresh)
        except CacheUnavailable as error:
            logger.warning("Cache write failed: %s", error)

    usage = Usage(input_tokens=result.input_tokens, output_tokens=result.output_tokens)
    cost = calculate_cost(result.model, result.input_tokens, result.output_tokens)
    return build_response(started, provider, fresh, status, usage, cost, 0)


def build_response(
    started: float,
    provider: LLMProvider,
    answer: CachedAnswer,
    status: CacheStatus,
    usage: Usage,
    cost: float,
    saved: float,
) -> ChatResponse:
    latency_ms = (time.perf_counter() - started) * 1000
    # Log numbers only. Prompts can contain private information.
    logger.info(
        "chat cache=%s model=%s in=%d out=%d cost=$%.8f saved=$%.8f latency=%.1fms stop=%s",
        status,
        answer.model,
        usage.input_tokens,
        usage.output_tokens,
        cost,
        saved,
        latency_ms,
        answer.stop_reason,
    )
    return ChatResponse(
        answer=answer.text,
        provider=provider.name,
        model=answer.model,
        stop_reason=answer.stop_reason,
        cache_status=status,
        usage=usage,
        cost_usd=cost,
        saved_usd=saved,
        latency_ms=round(latency_ms, 1),
    )
