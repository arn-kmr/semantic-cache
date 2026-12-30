"""L2 cache: reuse an answer when a question with a similar meaning was asked before."""

import logging
import uuid
from dataclasses import dataclass

from pydantic import ValidationError
from redis.asyncio import Redis
from redis.commands.search.field import TagField, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query
from redis.exceptions import RedisError, ResponseError

from app.cache.exact import CachedAnswer, CacheUnavailable, normalize
from app.cache.verifier import Verifier
from app.embeddings.service import Embedder, TextTooLong, Vector
from app.metrics import prometheus as metrics

logger = logging.getLogger("uvicorn.error")


@dataclass(frozen=True)
class Match:
    """The closest stored question. Close does not mean it is close enough to use."""

    prompt: str
    answer: CachedAnswer
    similarity: float
    key: str


@dataclass(frozen=True)
class Decision:
    accepted: bool
    verification: float | None  # None if the verifier did not run


class SemanticCache:
    def __init__(
        self,
        redis: Redis,
        embedder: Embedder,
        ttl_seconds: int,
        threshold: float,
        verifier: Verifier | None = None,
        verifier_threshold: float = 1.0,
        namespace: str = "semantic:v2",
    ) -> None:
        self.redis = redis
        self.embedder = embedder
        self.ttl_seconds = ttl_seconds
        self.threshold = threshold
        self.verifier = verifier
        self.verifier_threshold = verifier_threshold
        # Vectors from different models cannot be compared, so each model gets its own index.
        model = embedder.model_name.replace("/", "-")
        self.index_name = f"{namespace}:{model}"
        self.key_prefix = f"{self.index_name}:"

    async def embed(self, prompt: str) -> Vector | None:
        """None means: skip the semantic cache for this prompt."""
        try:
            [vector] = await self.embedder.embed([normalize(prompt)])
            return vector
        except TextTooLong:
            return None
        except Exception:
            # Broad on purpose: a problem in the optional cache must not stop the answer.
            logger.exception("Embedding failed, skipping the semantic cache")
            return None

    async def decide(self, prompt: str, match: Match) -> Decision:
        """May we reuse the answer of `match` for `prompt`?"""
        # The cheap check first. Most questions stop here and never need the verifier.
        if match.similarity < self.threshold:
            return Decision(accepted=False, verification=None)
        if self.verifier is None:
            return Decision(accepted=True, verification=None)
        try:
            with metrics.STAGE.labels("verify").time():
                score = await self.verifier.same_meaning(
                    normalize(prompt), match.prompt
                )
        except Exception:
            # Without a check we cannot trust the match, so we treat it as a miss.
            logger.exception("Verification failed, not using the cached answer")
            return Decision(accepted=False, verification=None)
        return Decision(accepted=score >= self.verifier_threshold, verification=score)

    async def find_closest(self, vector: Vector, scope: str) -> Match | None:
        # Read it as: keep entries in this scope, then take the 1 nearest neighbour (KNN 1).
        query = (
            Query(f"(@scope:{{{scope}}})=>[KNN 1 @vector $vector AS distance]")
            .return_fields("prompt", "answer", "distance")
            .dialect(2)
        )
        try:
            result = await self.redis.ft(self.index_name).search(
                query, query_params={"vector": vector.tobytes()}
            )
        except ResponseError as error:
            if "not found" in str(error).lower():
                # First use, or Redis was emptied. Create the index and carry on.
                await self._create_index(len(vector))
                return None
            raise CacheUnavailable(f"{type(error).__name__}: {error}") from error
        except (RedisError, OSError) as error:
            raise CacheUnavailable(f"{type(error).__name__}: {error}") from error

        if not result.docs:
            return None
        document = result.docs[0]
        try:
            prompt = document.prompt
            answer = CachedAnswer.model_validate_json(document.answer)
        except (AttributeError, ValidationError):
            # The entry expired during the search, or it is damaged.
            return None
        # Redis returns a distance: 0 means identical. Similarity is the opposite.
        return Match(
            prompt=prompt,
            answer=answer,
            similarity=1 - float(document.distance),
            key=document.id,
        )

    async def remaining_ms(self, match: Match) -> int:
        """How long the entry will still live. Zero or less: it is already gone."""
        try:
            return await self.redis.pttl(match.key)
        except (RedisError, OSError) as error:
            raise CacheUnavailable(f"{type(error).__name__}: {error}") from error

    async def store(
        self, vector: Vector, scope: str, prompt: str, answer: CachedAnswer
    ) -> None:
        key = f"{self.key_prefix}{uuid.uuid4().hex}"
        entry = {
            "scope": scope,
            "prompt": normalize(prompt),
            "answer": answer.model_dump_json(),
            "vector": vector.tobytes(),
        }
        try:
            # A transaction runs both commands or neither, so no entry can live forever.
            async with self.redis.pipeline(transaction=True) as pipeline:
                pipeline.hset(key, mapping=entry)
                pipeline.expire(key, self.ttl_seconds)
                await pipeline.execute()
        except (RedisError, OSError) as error:
            raise CacheUnavailable(f"{type(error).__name__}: {error}") from error

    async def _create_index(self, dimensions: int) -> None:
        fields = [
            TagField("scope"),
            # FLAT compares with every vector: always exact, and fast enough at our size.
            VectorField(
                "vector",
                "FLAT",
                {"TYPE": "FLOAT32", "DIM": dimensions, "DISTANCE_METRIC": "COSINE"},
            ),
        ]
        definition = IndexDefinition(
            prefix=[self.key_prefix], index_type=IndexType.HASH
        )
        try:
            await self.redis.ft(self.index_name).create_index(
                fields, definition=definition
            )
        except (RedisError, OSError) as error:
            # Another request may have created it a moment earlier. That is fine.
            if "already exists" not in str(error).lower():
                raise CacheUnavailable(f"{type(error).__name__}: {error}") from error
