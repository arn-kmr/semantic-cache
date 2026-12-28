"""The FastAPI application: startup, shutdown and routes."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app import gateway
from app.cache.exact import ExactCache
from app.config import get_settings
from app.providers import create_provider
from app.providers.base import LLMProvider, ProviderError
from app.schemas import ChatRequest, ChatResponse, HealthResponse

logger = logging.getLogger("uvicorn.error")
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Code before `yield` runs at startup, code after it at shutdown."""
    app.state.provider = create_provider(settings)
    # One client for the whole app. It keeps a pool of reusable connections.
    # It connects on first use, so the API starts even when Redis is down.
    app.state.redis = Redis.from_url(
        settings.redis_url,
        decode_responses=True,
        socket_timeout=settings.redis_timeout_seconds,
        socket_connect_timeout=settings.redis_timeout_seconds,
    )
    yield
    await app.state.redis.aclose()
    await app.state.provider.aclose()


app = FastAPI(title=settings.app_name, lifespan=lifespan)


def get_redis(request: Request) -> Redis:
    """Give routes the shared Redis client. Tests can replace this function."""
    return request.app.state.redis


def get_provider(request: Request) -> LLMProvider:
    """Give routes the LLM provider chosen at startup."""
    return request.app.state.provider


def get_cache(redis: Annotated[Redis, Depends(get_redis)]) -> ExactCache:
    """Build the cache on top of the shared Redis client. This is cheap to create."""
    return ExactCache(redis, settings.cache_ttl_seconds)


@app.get("/health")
async def health(redis: Annotated[Redis, Depends(get_redis)]) -> HealthResponse:
    """Report whether the API and Redis are working.

    Redis being down is "degraded", not an error: the gateway can still
    answer by calling the LLM directly.
    """
    try:
        await redis.ping()
    except (RedisError, OSError) as error:
        # Log the reason: "down" could mean stopped, wrong port or wrong password.
        logger.warning("Redis check failed: %s: %s", type(error).__name__, error)
        return HealthResponse(status="degraded", api="up", redis="down")
    return HealthResponse(status="ok", api="up", redis="up")


@app.post("/v1/chat")
async def chat(
    body: ChatRequest,
    provider: Annotated[LLMProvider, Depends(get_provider)],
    cache: Annotated[ExactCache, Depends(get_cache)],
) -> ChatResponse:
    """Answer from the cache if possible, otherwise from the LLM."""
    try:
        return await gateway.answer(body, provider, cache)
    except ProviderError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error
