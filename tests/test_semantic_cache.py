"""Uses the real Redis, because vector search is hard to fake faithfully.

The embedder is fake: each question gets a hand-made vector, so scores are exact.
"""

import asyncio
import uuid

import numpy as np
import pytest
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.cache.exact import ExactCache
from app.cache.scope import Generations
from app.cache.semantic import SemanticCache
from app.config import get_settings
from app.embeddings.service import TextTooLong
from app.gateway import Gateway
from app.resilience import CircuitBreaker, SingleFlight
from app.schemas import ChatRequest
from tests.fakes import CountingProvider

# Vectors of length 1. The dot product with [1, 0] is simply the first number.
VECTORS = {
    "reset password": [1.0, 0.0],
    "forgot password": [0.95, 0.3122],
    "delete account": [0.85, 0.5268],
}


class FakeEmbedder:
    model_name = "fake/model"

    async def embed(self, texts):
        if texts == ["very long"]:
            raise TextTooLong
        if texts == ["crash"]:
            raise RuntimeError("model crashed")
        return [np.array(VECTORS[text], dtype=np.float32) for text in texts]


class FakeVerifier:
    """Says what we tell it to, and remembers what it was asked."""

    def __init__(self, score):
        self.score = score
        self.asked = []

    async def same_meaning(self, first, second):
        self.asked.append((first, second))
        if self.score is None:
            raise RuntimeError("model crashed")
        return self.score


class Setup:
    """Everything one test needs, in a private corner of Redis."""

    def __init__(self, redis, ttl=60, verifier=None):
        namespace = f"test:{uuid.uuid4().hex}"
        self.llm = CountingProvider()
        self.semantic = SemanticCache(
            redis, FakeEmbedder(), ttl, 0.90, verifier, 0.5, namespace
        )
        self.gateway = Gateway(
            self.llm,
            ExactCache(redis, ttl),
            self.semantic,
            Generations(redis),
            SingleFlight(),
            CircuitBreaker("Redis", max_failures=3, pause_seconds=10),
            llm_deadline_seconds=5,
        )
        # A unique tenant keeps the exact cache of each test separate too.
        self.tenant = namespace

    async def ask(self, prompt, tenant=None, **options):
        request = ChatRequest(prompt=prompt, **options)
        return await self.gateway.answer(request, tenant or self.tenant)


def run(check, **options):
    async def main():
        redis = Redis.from_url(
            get_settings().redis_url, decode_responses=True, socket_connect_timeout=1
        )
        try:
            try:
                await redis.ping()
            except (RedisError, OSError):
                pytest.skip("Redis is not running: docker compose up -d --wait")
            setup = Setup(redis, **options)
            try:
                await check(setup)
            finally:
                index = redis.ft(setup.semantic.index_name)
                try:
                    await index.dropindex(delete_documents=True)
                except RedisError:
                    pass  # this test never created the index
        finally:
            await redis.aclose()

    asyncio.run(main())


def test_similar_question_reuses_the_answer():
    async def check(s):
        first = await s.ask("reset password")
        second = await s.ask("forgot password")

        assert (first.cache_status, second.cache_status) == ("miss", "semantic_hit")
        assert second.answer == first.answer
        assert second.similarity == pytest.approx(0.95, abs=0.001)
        assert second.cost_usd == 0
        assert second.saved_usd == pytest.approx(0.00027)
        assert s.llm.calls == 1

    run(check)


def test_question_below_the_threshold_calls_the_llm():
    async def check(s):
        await s.ask("reset password")
        other = await s.ask("delete account")

        assert other.cache_status == "miss"
        assert other.similarity == pytest.approx(
            0.85, abs=0.001
        )  # reported on a miss too
        assert s.llm.calls == 2

    run(check)


def test_same_text_is_still_an_exact_hit():
    async def check(s):
        await s.ask("reset password")
        assert (await s.ask("reset password")).cache_status == "exact_hit"

    run(check)


def test_other_system_prompt_is_another_scope():
    async def check(s):
        await s.ask("reset password")
        other = await s.ask("forgot password", system="Answer in Hindi")

        assert other.cache_status == "miss"
        assert other.similarity is None

    run(check)


def test_other_tenant_never_gets_the_answer():
    """Same Redis, same index, nearly the same question. Only the tenant differs."""

    async def check(s):
        first = await s.ask("reset password")
        other = await s.ask("forgot password", tenant=s.tenant + "-other")

        # The closest question exists, but the other tenant cannot even see its score.
        assert (other.cache_status, other.similarity) == ("miss", None)
        assert other.answer != first.answer
        # The first tenant still gets its own answer, not the newer one.
        assert (await s.ask("forgot password")).answer == first.answer

    run(check)


def test_invalidation_also_reaches_the_semantic_cache():
    async def check(s):
        await s.ask("reset password", topic="login")
        assert (
            await s.ask("forgot password", topic="login")
        ).cache_status == "semantic_hit"

        await s.gateway.generations.invalidate(s.tenant, "login")

        after = await s.ask("forgot password", topic="login")
        assert (after.cache_status, after.similarity) == ("miss", None)

    run(check)


def test_repeated_rewording_becomes_an_exact_hit():
    async def check(s):
        first = await s.ask("reset password")
        assert (await s.ask("forgot password")).cache_status == "semantic_hit"
        again = await s.ask("forgot password")
        assert (again.cache_status, again.answer) == ("exact_hit", first.answer)

    run(check)


def test_remembered_wording_does_not_outlive_the_original():
    async def check(s):
        await s.ask("reset password")
        await asyncio.sleep(1.2)
        assert (await s.ask("forgot password")).cache_status == "semantic_hit"
        assert (await s.ask("forgot password")).cache_status == "exact_hit"
        await asyncio.sleep(1)  # the copy is only 1 s old, but the original has expired
        assert (await s.ask("forgot password")).cache_status == "miss"

    run(check, ttl=2)


def test_semantic_hits_are_not_added_to_the_semantic_cache():
    """ "delete account" is close to "forgot password" (0.97) but not to "reset password"."""

    async def check(s):
        await s.ask("reset password")
        assert (await s.ask("forgot password")).cache_status == "semantic_hit"
        assert (await s.ask("delete account")).cache_status == "miss"

    run(check)


def test_entries_expire():
    async def check(s):
        await s.ask("reset password")
        await asyncio.sleep(1.2)
        assert (await s.ask("forgot password")).cache_status == "miss"

    run(check, ttl=1)


@pytest.mark.parametrize("prompt", ["very long", "crash"])
def test_embedding_problems_only_disable_the_semantic_part(prompt):
    async def check(s):
        assert (await s.ask(prompt)).cache_status == "miss"
        assert (await s.ask(prompt)).cache_status == "exact_hit"

    run(check)


def test_incomplete_answers_are_not_stored():
    async def check(s):
        s.llm.stop_reason = "max_tokens"
        await s.ask("reset password")
        second = await s.ask("forgot password")

        assert second.cache_status == "miss"
        assert second.similarity is None

    run(check)


def test_many_first_requests_can_create_the_index_together():
    async def check(s):
        # Different topics, so these are 10 separate questions that all find no index.
        answers = await asyncio.gather(
            *[s.ask("reset password", topic=f"t{i}") for i in range(10)]
        )
        assert {a.cache_status for a in answers} == {"miss"}
        assert (
            await s.ask("forgot password", topic="t3")
        ).cache_status == "semantic_hit"

    run(check)


def test_waiting_callers_share_a_semantic_hit():
    async def check(s):
        await s.ask("reset password")
        answers = await asyncio.gather(*[s.ask("forgot password") for _ in range(10)])
        # Whoever arrives a moment later already finds the wording in L1.
        assert {a.cache_status for a in answers} <= {"semantic_hit", "exact_hit"}
        assert s.llm.calls == 1

    run(check)


def test_verifier_can_confirm_a_match():
    verifier = FakeVerifier(0.8)

    async def check(s):
        await s.ask("reset password")
        second = await s.ask("forgot password")

        assert second.cache_status == "semantic_hit"
        assert second.verification == 0.8
        assert verifier.asked == [("forgot password", "reset password")]

    run(check, verifier=verifier)


@pytest.mark.parametrize("score", [0.1, None])
def test_verifier_can_reject_a_match_and_a_crash_counts_as_rejection(score):
    async def check(s):
        await s.ask("reset password")
        second = await s.ask("forgot password")

        assert second.cache_status == "miss"
        assert second.answer == "answer 2"  # a fresh answer, not the cached one

    run(check, verifier=FakeVerifier(score))


def test_verifier_is_not_used_for_distant_questions():
    verifier = FakeVerifier(1.0)

    async def check(s):
        await s.ask("reset password")
        assert (await s.ask("delete account")).cache_status == "miss"
        assert verifier.asked == []

    run(check, verifier=verifier)
