"""The main flow: exact cache, semantic cache with verification, then the LLM."""

import logging
import time

from app.cache.exact import CachedAnswer, CacheUnavailable, ExactCache, make_key
from app.cache.semantic import SemanticCache, make_scope
from app.embeddings.service import Vector
from app.metrics.cost import calculate_cost
from app.providers.base import LLMProvider, LLMResult
from app.schemas import CacheStatus, ChatRequest, ChatResponse, Usage

logger = logging.getLogger("uvicorn.error")


def is_cacheable(result: LLMResult) -> bool:
    """Only complete answers. Never repeat a cut-off or refused answer to everyone."""
    return result.stop_reason == "end_turn" and bool(result.text.strip())


async def answer(
    request: ChatRequest,
    provider: LLMProvider,
    exact: ExactCache,
    semantic: SemanticCache | None,
) -> ChatResponse:
    # perf_counter only moves forward. time.time() can jump if the clock is adjusted.
    started = time.perf_counter()
    key = make_key(request.prompt, provider.model, request.system)
    scope = make_scope(provider.model, request.system)
    status: CacheStatus = "miss"
    vector: Vector | None = None
    similarity: float | None = None
    verification: float | None = None

    try:
        # L1: the same text. Cheapest and safest, so it goes first.
        if cached := await exact.get(key):
            return build_hit(started, provider, cached, "exact_hit", None, None)

        # L2: a similar meaning.
        if semantic:
            vector = await semantic.embed(request.prompt)
        if semantic and vector is not None:
            match = await semantic.find_closest(vector, scope)
            if match:
                similarity = match.similarity
                # L3: is it really the same question?
                decision = await semantic.decide(request.prompt, match)
                verification = decision.verification
                if decision.accepted:
                    # We do not save this answer again under the new wording. Copies of
                    # copies could drift, step by step, away from the original question.
                    return build_hit(
                        started,
                        provider,
                        match.answer,
                        "semantic_hit",
                        similarity,
                        verification,
                    )
    except CacheUnavailable as error:
        # Fail open: a broken cache must not stop users from getting an answer.
        logger.warning("Cache read failed, calling the LLM: %s", error)
        status = "unavailable"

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
            await exact.set(key, fresh)
            if semantic and vector is not None:
                await semantic.store(vector, scope, request.prompt, fresh)
        except CacheUnavailable as error:
            logger.warning("Cache write failed: %s", error)

    usage = Usage(input_tokens=result.input_tokens, output_tokens=result.output_tokens)
    cost = calculate_cost(result.model, result.input_tokens, result.output_tokens)
    return build_response(
        started, provider, fresh, status, similarity, verification, usage, cost, 0
    )


def build_hit(
    started: float,
    provider: LLMProvider,
    cached: CachedAnswer,
    status: CacheStatus,
    similarity: float | None,
    verification: float | None,
) -> ChatResponse:
    """A hit uses no tokens and costs nothing. Report what the LLM call would have cost."""
    nothing = Usage(input_tokens=0, output_tokens=0)
    saved = calculate_cost(cached.model, cached.input_tokens, cached.output_tokens)
    return build_response(
        started, provider, cached, status, similarity, verification, nothing, 0, saved
    )


def build_response(
    started: float,
    provider: LLMProvider,
    answer: CachedAnswer,
    status: CacheStatus,
    similarity: float | None,
    verification: float | None,
    usage: Usage,
    cost: float,
    saved: float,
) -> ChatResponse:
    latency_ms = (time.perf_counter() - started) * 1000
    # Log numbers only. Prompts can contain private information.
    logger.info(
        "chat cache=%s similarity=%s verification=%s model=%s in=%d out=%d cost=$%.8f saved=$%.8f "
        "latency=%.1fms stop=%s",
        status,
        "none" if similarity is None else f"{similarity:.3f}",
        "none" if verification is None else f"{verification:.3f}",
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
        similarity=None if similarity is None else round(similarity, 4),
        verification=None if verification is None else round(verification, 4),
        usage=usage,
        cost_usd=cost,
        saved_usd=saved,
        latency_ms=round(latency_ms, 1),
    )
