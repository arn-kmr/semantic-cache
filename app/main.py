"""The FastAPI application: startup, shutdown and routes."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Request
from pydantic import BaseModel
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.config import get_settings

logger = logging.getLogger("uvicorn.error")
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Code before `yield` runs at startup, code after it at shutdown."""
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


app = FastAPI(title=settings.app_name, lifespan=lifespan)


def get_redis(request: Request) -> Redis:
    """Give routes the shared Redis client. Tests can replace this function."""
    return request.app.state.redis


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    api: Literal["up"]
    redis: Literal["up", "down"]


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
