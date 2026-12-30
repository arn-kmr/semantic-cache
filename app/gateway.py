"""The main flow: policy, exact cache, semantic cache with verification, then the LLM."""

import logging
import time
from dataclasses import dataclass

from app.cache.exact import CachedAnswer, CacheUnavailable, ExactCache, make_key
from app.cache.policy import bypass_reason
from app.cache.scope import Generations, make_scope
from app.cache.semantic import SemanticCache
from app.embeddings.service import Vector
from app.metrics.cost import calculate_cost
from app.providers.base import LLMProvider, LLMResult
from app.schemas import CacheStatus, ChatRequest, ChatResponse, Usage

logger = logging.getLogger("uvicorn.error")


@dataclass
class Lookup:
    """What we learned while looking in the cache. `cached` is only set on a hit."""

    status: CacheStatus = "miss"
    cached: CachedAnswer | None = None
    bypass_reason: str | None = None
    similarity: float | None = None
    verification: float | None = None
    # Kept for saving the new answer after a miss.
    scope: str = ""
    vector: Vector | None = None


@dataclass
class Gateway:
    provider: LLMProvider
    exact: ExactCache
    semantic: SemanticCache | None
    generations: Generations

    async def answer(self, request: ChatRequest, tenant: str) -> ChatResponse:
        # perf_counter only moves forward. time.time() can jump if the clock is adjusted.
        started = time.perf_counter()
        lookup = await self._look_up(request, tenant)
        if lookup.cached:
            return self._respond(started, lookup, lookup.cached)

        result = await self.provider.complete(request.prompt, request.system)
        fresh = CachedAnswer(
            text=result.text,
            model=result.model,
            stop_reason=result.stop_reason,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
        )
        # Only save after a normal miss. After a bypass we must not, and after a failed
        # read the write would only wait for another timeout.
        if lookup.status == "miss" and is_cacheable(result):
            await self._save(request, lookup, fresh)
        return self._respond(started, lookup, fresh)

    async def _look_up(self, request: ChatRequest, tenant: str) -> Lookup:
        reason = bypass_reason(request.prompt) if request.use_cache else "client"
        if reason:
            return Lookup(status="bypass", bypass_reason=reason)

        lookup = Lookup()
        try:
            # Read the generation before calling the LLM. If the cache is invalidated while
            # the LLM is working, the answer is saved under the old generation and never used.
            generation = await self.generations.current(tenant, request.topic)
            lookup.scope = make_scope(
                tenant, request.topic, self.provider.model, request.system, generation
            )

            # L1: the same text. Cheapest and safest, so it goes first.
            lookup.cached = await self.exact.get(make_key(request.prompt, lookup.scope))
            if lookup.cached:
                lookup.status = "exact_hit"
            elif self.semantic:
                await self._look_up_semantic(self.semantic, request.prompt, lookup)
        except CacheUnavailable as error:
            # Fail open: a broken cache must not stop users from getting an answer.
            logger.warning("Cache read failed, calling the LLM: %s", error)
            lookup.status = "unavailable"
        return lookup

    async def _look_up_semantic(
        self, semantic: SemanticCache, prompt: str, lookup: Lookup
    ) -> None:
        # L2: a similar meaning.
        lookup.vector = await semantic.embed(prompt)
        if lookup.vector is None:
            return
        match = await semantic.find_closest(lookup.vector, lookup.scope)
        if match is None:
            return
        lookup.similarity = match.similarity
        # L3: is it really the same question?
        decision = await semantic.decide(prompt, match)
        lookup.verification = decision.verification
        if decision.accepted:
            # We do not save this answer again under the new wording. Copies of copies
            # could drift, step by step, away from the original question.
            lookup.status = "semantic_hit"
            lookup.cached = match.answer

    async def _save(
        self, request: ChatRequest, lookup: Lookup, answer: CachedAnswer
    ) -> None:
        try:
            await self.exact.set(make_key(request.prompt, lookup.scope), answer)
            if self.semantic and lookup.vector is not None:
                await self.semantic.store(
                    lookup.vector, lookup.scope, request.prompt, answer
                )
        except CacheUnavailable as error:
            logger.warning("Cache write failed: %s", error)

    def _respond(
        self, started: float, lookup: Lookup, answer: CachedAnswer
    ) -> ChatResponse:
        price = calculate_cost(answer.model, answer.input_tokens, answer.output_tokens)
        is_hit = lookup.cached is not None
        response = ChatResponse(
            answer=answer.text,
            provider=self.provider.name,
            model=answer.model,
            stop_reason=answer.stop_reason,
            cache_status=lookup.status,
            bypass_reason=lookup.bypass_reason,
            similarity=rounded(lookup.similarity),
            verification=rounded(lookup.verification),
            # A hit uses no tokens. Report what the LLM call would have cost as the saving.
            usage=Usage(
                input_tokens=0 if is_hit else answer.input_tokens,
                output_tokens=0 if is_hit else answer.output_tokens,
            ),
            cost_usd=0 if is_hit else price,
            saved_usd=price if is_hit else 0,
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
        )
        # Log everything except the answer: texts can contain private information.
        logger.info("chat %s", response.model_dump_json(exclude={"answer"}))
        return response


def is_cacheable(result: LLMResult) -> bool:
    """Only complete answers. Never repeat a cut-off or refused answer to everyone."""
    return result.stop_reason == "end_turn" and bool(result.text.strip())


def rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 4)
