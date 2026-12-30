"""The main flow: policy, exact cache, semantic cache with verification, then the LLM."""

import asyncio
import logging
import time
from dataclasses import dataclass, replace

from app.cache.exact import CachedAnswer, CacheUnavailable, ExactCache, make_key
from app.cache.policy import bypass_reason
from app.cache.scope import Generations, make_scope
from app.cache.semantic import Match, SemanticCache
from app.embeddings.service import Vector
from app.metrics import prometheus as metrics
from app.metrics.cost import calculate_cost
from app.providers.base import LLMProvider, ProviderError
from app.resilience import CircuitBreaker, CircuitOpen, SingleFlight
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
class Outcome:
    lookup: Lookup
    answer: CachedAnswer


@dataclass
class Gateway:
    provider: LLMProvider
    exact: ExactCache
    semantic: SemanticCache | None
    generations: Generations
    # These two remember things between requests, so the whole app shares one of each.
    flights: SingleFlight[Outcome]
    breaker: CircuitBreaker
    llm_deadline_seconds: float

    async def answer(self, request: ChatRequest, tenant: str) -> ChatResponse:
        # perf_counter only moves forward. time.time() can jump if the clock is adjusted.
        started = time.perf_counter()
        try:
            return await self._answer(request, tenant, started)
        except ProviderError:
            metrics.REQUESTS.labels("error").inc()
            metrics.LATENCY.labels("error").observe(time.perf_counter() - started)
            raise

    async def _answer(
        self, request: ChatRequest, tenant: str, started: float
    ) -> ChatResponse:
        reason = bypass_reason(request.prompt) if request.use_cache else "client"
        if reason:
            metrics.BYPASSES.labels(reason).inc()
            lookup = Lookup(status="bypass", bypass_reason=reason)
            return self._respond(started, lookup, await self._ask_llm(request))

        # L1: the same text. Cheapest and safest, so it goes first.
        lookup = await self._look_up_exact(request, tenant)
        if lookup.cached:
            return self._respond(started, lookup, lookup.cached)

        # Everything after this is expensive. If the same question is already being
        # answered for somebody else, wait for that answer.
        key = make_key(request.prompt, lookup.scope)
        outcome, joined = await self.flights.run(
            key, lambda: self._resolve(request, lookup)
        )
        lookup = outcome.lookup
        if joined and not lookup.cached:
            # The first caller paid for the LLM call. This one did not.
            lookup = replace(lookup, status="coalesced", cached=outcome.answer)
        return self._respond(started, lookup, outcome.answer)

    async def _resolve(self, request: ChatRequest, lookup: Lookup) -> Outcome:
        """L2 and L3, then the LLM. Runs once, even if many callers wait for it."""
        if self.semantic and lookup.status != "unavailable":
            await self._look_up_semantic(self.semantic, request, lookup)
        if lookup.cached:
            return Outcome(lookup, lookup.cached)

        fresh = await self._ask_llm(request)
        # After a failed read the write would only wait for another timeout.
        if lookup.status == "miss" and is_cacheable(fresh):
            await self._save(request, lookup, fresh)
        return Outcome(lookup, fresh)

    async def _ask_llm(self, request: ChatRequest) -> CachedAnswer:
        try:
            # A limit for everything together, including the retries inside the SDK.
            with metrics.STAGE.labels("llm").time():
                async with asyncio.timeout(self.llm_deadline_seconds):
                    result = await self.provider.complete(
                        request.prompt, request.system
                    )
        except TimeoutError as error:
            raise ProviderError("The LLM took too long to answer", 504) from error
        # Count the cost here and not in the response: we also pay if the user has left.
        metrics.TOKENS.labels("input").inc(result.input_tokens)
        metrics.TOKENS.labels("output").inc(result.output_tokens)
        metrics.COST.inc(
            calculate_cost(result.model, result.input_tokens, result.output_tokens)
        )
        return CachedAnswer(
            text=result.text,
            model=result.model,
            stop_reason=result.stop_reason,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
        )

    async def _look_up_exact(self, request: ChatRequest, tenant: str) -> Lookup:
        def scope(generation: str) -> str:
            model = self.provider.model
            return make_scope(tenant, request.topic, model, request.system, generation)

        lookup = Lookup()
        try:
            with (
                metrics.STAGE.labels("exact").time(),
                self.breaker.guard(CacheUnavailable),
            ):
                # Read the generation before calling the LLM. If the cache is invalidated
                # while the LLM is working, the answer is saved under the old generation
                # and never used.
                lookup.scope = scope(
                    await self.generations.current(tenant, request.topic)
                )
                lookup.cached = await self.exact.get(
                    make_key(request.prompt, lookup.scope)
                )
        except (CacheUnavailable, CircuitOpen) as error:
            self._cache_failed(lookup, error)
            # Still needed, to recognise the same question at the same time.
            lookup.scope = scope("unavailable")
        if lookup.cached:
            lookup.status = "exact_hit"
        return lookup

    def _cache_failed(self, lookup: Lookup, error: Exception) -> None:
        # Fail open: a broken cache must not stop users from getting an answer.
        lookup.status = "unavailable"
        if not isinstance(error, CircuitOpen):  # the breaker reports the pause itself
            logger.warning("Cache read failed, calling the LLM: %s", error)

    async def _look_up_semantic(
        self, semantic: SemanticCache, request: ChatRequest, lookup: Lookup
    ) -> None:
        # L2: a similar meaning.
        with metrics.STAGE.labels("embed").time():
            lookup.vector = await semantic.embed(request.prompt)
        if lookup.vector is None:
            return
        try:
            with (
                metrics.STAGE.labels("search").time(),
                self.breaker.guard(CacheUnavailable),
            ):
                match = await semantic.find_closest(lookup.vector, lookup.scope)
        except (CacheUnavailable, CircuitOpen) as error:
            self._cache_failed(lookup, error)
            return
        if match is None:
            return
        lookup.similarity = match.similarity
        # L3: is it really the same question?
        decision = await semantic.decide(request.prompt, match)
        lookup.verification = decision.verification
        if decision.verification is not None:
            metrics.VERIFICATIONS.labels(
                "accepted" if decision.accepted else "rejected"
            ).inc()
        if decision.accepted:
            lookup.status = "semantic_hit"
            lookup.cached = match.answer
            await self._remember_wording(semantic, request, lookup, match)

    async def _remember_wording(
        self,
        semantic: SemanticCache,
        request: ChatRequest,
        lookup: Lookup,
        match: Match,
    ) -> None:
        """Next time, exactly this wording is a fast L1 hit and needs no verifier.

        Only in L1, not in L2: there, copies of copies could drift, step by step, away from
        the original question.
        """
        try:
            with self.breaker.guard(CacheUnavailable):
                # The copy ends together with the original. A full TTL would let an old
                # answer live longer than allowed.
                remaining = await semantic.remaining_ms(match)
                if remaining > 0:
                    key = make_key(request.prompt, lookup.scope)
                    await self.exact.set(key, match.answer, remaining)
        except (CacheUnavailable, CircuitOpen) as error:
            logger.warning("Cache write failed: %s", error)

    async def _save(
        self, request: ChatRequest, lookup: Lookup, answer: CachedAnswer
    ) -> None:
        try:
            with self.breaker.guard(CacheUnavailable):
                await self.exact.set(make_key(request.prompt, lookup.scope), answer)
                if self.semantic and lookup.vector is not None:
                    await self.semantic.store(
                        lookup.vector, lookup.scope, request.prompt, answer
                    )
        except (CacheUnavailable, CircuitOpen) as error:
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
        metrics.REQUESTS.labels(lookup.status).inc()
        metrics.LATENCY.labels(lookup.status).observe(response.latency_ms / 1000)
        metrics.SAVED.inc(response.saved_usd)
        # Log everything except the answer: texts can contain private information.
        logger.info("chat %s", response.model_dump_json(exclude={"answer"}))
        return response


def is_cacheable(answer: CachedAnswer) -> bool:
    """Only complete answers. Never repeat a cut-off or refused answer to everyone."""
    return answer.stop_reason == "end_turn" and bool(answer.text.strip())


def rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 4)
