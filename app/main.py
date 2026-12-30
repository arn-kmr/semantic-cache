"""The FastAPI application: startup, shutdown and routes."""

import asyncio
import logging
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from fastapi.security import APIKeyHeader
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.cache.exact import CacheUnavailable, ExactCache
from app.cache.scope import Generations
from app.cache.semantic import SemanticCache
from app.cache.verifier import Verifier
from app.config import get_settings
from app.embeddings.service import Embedder, TextTooLong, cosine_similarity
from app.gateway import Gateway
from app.metrics.prometheus import REDIS_PAUSED
from app.providers import create_provider
from app.providers.base import LLMProvider, ProviderError
from app.resilience import CircuitBreaker, SingleFlight
from app.schemas import (
    TOPIC_PATTERN,
    ChatRequest,
    ChatResponse,
    HealthResponse,
    InvalidateResponse,
    SimilarityRequest,
    SimilarityResponse,
)

logger = logging.getLogger("uvicorn.error")
settings = get_settings()
DEMO_PAGE = Path(__file__).parent / "static" / "index.html"


async def load_embedder() -> Embedder | None:
    """Load the model at startup, so the first user does not have to wait for it."""
    try:
        return await asyncio.to_thread(
            Embedder, settings.embedding_model, settings.embedding_cache_dir
        )
    except Exception:
        # Broad on purpose: whatever went wrong, chat still works without embeddings.
        logger.exception("Could not load the embedding model, continuing without it")
        return None


async def load_verifier() -> Verifier | None:
    if not settings.verifier_enabled:
        return None
    try:
        return await asyncio.to_thread(
            Verifier, settings.verifier_model, settings.embedding_cache_dir
        )
    except Exception:
        logger.exception(
            "Could not load the verifier, using the strict threshold instead"
        )
        return None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Code before `yield` runs at startup, code after it at shutdown."""
    if settings.llm_provider != "mock" and not settings.api_keys:
        logger.warning(
            "API_KEYS is empty: everybody who reaches this server can spend money"
        )
    app.state.provider = create_provider(settings)
    app.state.embedder = await load_embedder()
    app.state.verifier = await load_verifier()
    # One client for the whole app. It keeps a pool of reusable connections.
    # It connects on first use, so the API starts even when Redis is down.
    app.state.redis = Redis.from_url(
        settings.redis_url,
        decode_responses=True,
        socket_timeout=settings.redis_timeout_seconds,
        socket_connect_timeout=settings.redis_timeout_seconds,
    )
    app.state.flights = SingleFlight()
    app.state.breaker = CircuitBreaker(
        "Redis", settings.redis_max_failures, settings.redis_pause_seconds
    )
    yield
    await app.state.redis.aclose()
    await app.state.provider.aclose()


app = FastAPI(title=settings.app_name, lifespan=lifespan)

# Reads the X-API-Key header and adds an "Authorize" button to /docs.
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def get_tenant(key: Annotated[str | None, Depends(api_key_header)]) -> str:
    """Find out who is calling. The tenant comes from the secret key and never from the
    request body, because there anybody could write another customer's name."""
    if not settings.api_keys:
        return "default"
    for tenant, secret in settings.api_keys.items():
        # A normal == stops at the first wrong character, and that tiny time difference
        # can help to guess a key. compare_digest always takes the same time.
        if key and secrets.compare_digest(
            key.encode(), secret.get_secret_value().encode()
        ):
            return tenant
    raise HTTPException(status_code=401, detail="Missing or wrong X-API-Key")


def get_redis(request: Request) -> Redis:
    """Give routes the shared Redis client. Tests can replace this function."""
    return request.app.state.redis


def get_provider(request: Request) -> LLMProvider:
    """Give routes the LLM provider chosen at startup."""
    return request.app.state.provider


def get_embedder(request: Request) -> Embedder:
    if request.app.state.embedder is None:
        raise HTTPException(
            status_code=503, detail="The embedding model is not available"
        )
    return request.app.state.embedder


def get_cache(redis: Annotated[Redis, Depends(get_redis)]) -> ExactCache:
    """Build the cache on top of the shared Redis client. This is cheap to create."""
    return ExactCache(redis, settings.cache_ttl_seconds)


def get_semantic_cache(
    request: Request, redis: Annotated[Redis, Depends(get_redis)]
) -> SemanticCache | None:
    """None when it is switched off or the embedding model could not be loaded."""
    embedder = request.app.state.embedder
    if embedder is None or not settings.semantic_cache_enabled:
        return None
    verifier = request.app.state.verifier
    return SemanticCache(
        redis,
        embedder,
        settings.cache_ttl_seconds,
        # Without the second check, only accept matches that are almost identical.
        settings.semantic_threshold if verifier else settings.semantic_strict_threshold,
        verifier,
        settings.verifier_threshold,
    )


def get_generations(redis: Annotated[Redis, Depends(get_redis)]) -> Generations:
    return Generations(redis)


def get_gateway(
    request: Request,
    provider: Annotated[LLMProvider, Depends(get_provider)],
    exact: Annotated[ExactCache, Depends(get_cache)],
    semantic: Annotated[SemanticCache | None, Depends(get_semantic_cache)],
    generations: Annotated[Generations, Depends(get_generations)],
) -> Gateway:
    return Gateway(
        provider,
        exact,
        semantic,
        generations,
        request.app.state.flights,
        request.app.state.breaker,
        settings.llm_deadline_seconds,
    )


@app.get("/", include_in_schema=False)
async def demo_page() -> FileResponse:
    """A small page to try the cache in the browser."""
    return FileResponse(DEMO_PAGE)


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


@app.get("/metrics", include_in_schema=False)
async def metrics(request: Request) -> Response:
    """Numbers for Prometheus. On a public server, set METRICS_ENABLED=false."""
    if not settings.metrics_enabled:
        raise HTTPException(status_code=404)
    REDIS_PAUSED.set(request.app.state.breaker.open_until is not None)
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/v1/chat")
async def chat(
    body: ChatRequest,
    tenant: Annotated[str, Depends(get_tenant)],
    gateway: Annotated[Gateway, Depends(get_gateway)],
) -> ChatResponse:
    """Answer from a cache if possible, otherwise from the LLM."""
    try:
        return await gateway.answer(body, tenant)
    except ProviderError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error


@app.delete("/v1/cache")
async def invalidate_cache(
    tenant: Annotated[str, Depends(get_tenant)],
    generations: Annotated[Generations, Depends(get_generations)],
    topic: Annotated[str | None, Query(pattern=TOPIC_PATTERN)] = None,
) -> InvalidateResponse:
    """Forget your own saved answers: those of one topic, or all of them."""
    try:
        await generations.invalidate(tenant, topic)
    except CacheUnavailable as error:
        # Do not fail open here. The caller must know that old answers may still be used.
        logger.error("Invalidation failed: %s", error)
        raise HTTPException(
            status_code=503,
            detail="The cache is not reachable. Nothing was invalidated.",
        ) from error
    return InvalidateResponse(tenant=tenant, topic=topic)


@app.post("/v1/similarity")
async def similarity(
    body: SimilarityRequest,
    tenant: Annotated[str, Depends(get_tenant)],  # only checks the key
    embedder: Annotated[Embedder, Depends(get_embedder)],
) -> SimilarityResponse:
    """Compare the meaning of two texts. For learning and debugging."""
    try:
        first, second = await embedder.embed([body.first, body.second])
    except TextTooLong as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return SimilarityResponse(similarity=round(cosine_similarity(first, second), 4))
