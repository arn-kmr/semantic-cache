import asyncio

import pytest

from app.cache.exact import ExactCache
from app.cache.scope import Generations
from app.gateway import Gateway
from app.providers.base import ProviderError
from app.resilience import CircuitBreaker, CircuitOpen, SingleFlight
from app.schemas import ChatRequest
from tests.fakes import CountingProvider, FakeRedis


class SlowProvider(CountingProvider):
    """Waits a moment, so other requests can arrive meanwhile."""

    def __init__(self, seconds=0.05, error=None):
        super().__init__()
        self.seconds = seconds
        self.error = error

    async def complete(self, prompt, system=None):
        result = await super().complete(prompt, system)
        await asyncio.sleep(self.seconds)
        if self.error:
            raise self.error
        return result


def make_gateway(llm, redis=None, deadline=5):
    redis = redis or FakeRedis()
    breaker = CircuitBreaker("Redis", max_failures=3, pause_seconds=10)
    return Gateway(
        llm,
        ExactCache(redis, 60),
        None,
        Generations(redis),
        SingleFlight(),
        breaker,
        deadline,
    )


def ask(gateway, prompt="What is Redis?", tenant="acme", **extra):
    return gateway.answer(ChatRequest(prompt=prompt, **extra), tenant)


# --- Single-flight ---


def test_100_equal_questions_make_one_llm_call():
    async def check():
        llm = SlowProvider()
        gateway = make_gateway(llm)
        answers = await asyncio.gather(*[ask(gateway) for _ in range(100)])

        assert llm.calls == 1
        statuses = [a.cache_status for a in answers]
        assert (statuses.count("miss"), statuses.count("coalesced")) == (1, 99)
        assert len([a for a in answers if a.cost_usd > 0]) == 1
        assert (await ask(gateway)).cache_status == "exact_hit"

    asyncio.run(check())


def test_only_equal_questions_of_one_tenant_are_combined():
    async def check():
        llm = SlowProvider()
        gateway = make_gateway(llm)
        await asyncio.gather(
            ask(gateway),
            ask(gateway, prompt="What is Docker?"),
            ask(gateway, tenant="globex"),
            ask(gateway, system="Answer in Hindi"),
        )
        assert llm.calls == 4

    asyncio.run(check())


def test_bypassed_questions_are_never_combined():
    async def check():
        llm = SlowProvider()
        gateway = make_gateway(llm)
        await asyncio.gather(
            *[ask(gateway, prompt="Where is my order?") for _ in range(3)]
        )
        assert llm.calls == 3

    asyncio.run(check())


def test_all_waiting_callers_get_the_error_and_the_next_one_tries_again():
    async def check():
        llm = SlowProvider(error=ProviderError("LLM is down"))
        gateway = make_gateway(llm)
        results = await asyncio.gather(
            *[ask(gateway) for _ in range(5)], return_exceptions=True
        )
        assert [type(r) for r in results] == [ProviderError] * 5
        assert llm.calls == 1

        llm.error = None
        assert (await ask(gateway)).cache_status == "miss"

    asyncio.run(check())


def test_first_caller_leaving_does_not_hurt_the_others():
    async def check():
        llm = SlowProvider()
        gateway = make_gateway(llm)
        first = asyncio.create_task(ask(gateway))
        await asyncio.sleep(0.01)
        second = asyncio.create_task(ask(gateway))
        await asyncio.sleep(0.01)
        first.cancel()

        assert (await second).answer == "answer 1"
        assert llm.calls == 1

    asyncio.run(check())


def test_questions_are_combined_even_without_redis():
    async def check():
        llm, redis = SlowProvider(), FakeRedis()
        redis.is_up = False
        gateway = make_gateway(llm, redis)
        await asyncio.gather(*[ask(gateway) for _ in range(20)])
        assert llm.calls == 1

    asyncio.run(check())


# --- Deadline ---


def test_a_hanging_llm_ends_in_a_clear_error():
    async def check():
        with pytest.raises(ProviderError) as caught:
            await ask(make_gateway(SlowProvider(seconds=30), deadline=0.05))
        assert caught.value.status_code == 504

    asyncio.run(check())


# --- Circuit breaker ---


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def call(breaker, works):
    """Returns "ok", "failed" or "refused"."""
    try:
        with breaker.guard(ConnectionError):
            if not works:
                raise ConnectionError
    except ConnectionError:
        return "failed"
    except CircuitOpen:
        return "refused"
    return "ok"


def test_breaker_opens_after_repeated_failures_and_recovers():
    clock = Clock()
    breaker = CircuitBreaker("x", max_failures=3, pause_seconds=10, clock=clock)

    assert [call(breaker, False) for _ in range(5)] == ["failed"] * 3 + ["refused"] * 2

    clock.now = 10
    assert call(breaker, False) == "failed"  # one try after the pause
    assert call(breaker, True) == "refused"  # which starts a new pause

    clock.now = 20
    assert [call(breaker, True) for _ in range(3)] == ["ok"] * 3


def test_only_failures_in_a_row_count():
    breaker = CircuitBreaker("x", max_failures=3, pause_seconds=10)
    results = [
        call(breaker, works) for works in (False, False, True, False, False, True)
    ]
    assert "refused" not in results


def test_only_one_caller_tries_after_the_pause():
    clock = Clock()
    breaker = CircuitBreaker("x", max_failures=1, pause_seconds=10, clock=clock)
    call(breaker, False)
    clock.now = 10

    with breaker.guard(ConnectionError):
        assert call(breaker, True) == "refused"  # arrives while the first one is trying
    assert call(breaker, True) == "ok"


def test_gateway_stops_asking_a_broken_redis():
    async def check():
        llm, redis = SlowProvider(seconds=0), FakeRedis()
        redis.is_up = False
        gateway = make_gateway(llm, redis)
        for i in range(10):
            assert (await ask(gateway, prompt=f"q {i}")).cache_status == "unavailable"
        assert len(redis.calls) == 3  # not 10

    asyncio.run(check())
