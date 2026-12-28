"""Checks against the real Redis. Skipped when it is not running.

Patch 0 taught us why: tests with a fake passed while the real connection was broken.
"""

import asyncio
import uuid

import pytest
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.cache.exact import CachedAnswer, CacheUnavailable, ExactCache, make_key
from app.config import get_settings

ANSWER = CachedAnswer(
    text="नमस्ते, a data store",
    model="mock",
    stop_reason="end_turn",
    input_tokens=1,
    output_tokens=2,
)


def with_redis(check, url=None):
    async def run():
        redis = Redis.from_url(
            url or get_settings().redis_url,
            decode_responses=True,
            socket_connect_timeout=1,
        )
        try:
            if url is None:
                try:
                    await redis.ping()
                except (RedisError, OSError):
                    pytest.skip("Redis is not running: docker compose up -d --wait")
            await check(redis)
        finally:
            await redis.aclose()

    asyncio.run(run())


def test_answer_survives_a_round_trip_and_expires():
    async def check(redis):
        cache = ExactCache(redis, ttl_seconds=1)
        key = make_key(f"test {uuid.uuid4()}", "mock", None)

        assert await cache.get(key) is None
        await cache.set(key, ANSWER)
        assert await cache.get(key) == ANSWER

        await asyncio.sleep(1.2)
        assert await cache.get(key) is None

    with_redis(check)


def test_unreachable_redis_raises_our_own_error():
    async def check(redis):
        with pytest.raises(CacheUnavailable):
            await ExactCache(redis, ttl_seconds=1).get("any")

    with_redis(check, url="redis://127.0.0.1:1/0")
