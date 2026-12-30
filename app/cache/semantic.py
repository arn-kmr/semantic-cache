"""L2 cache: reuse an answer when a question with a similar meaning was asked before."""

import hashlib
import json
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
from app.embeddings.service import Embedder, TextTooLong, Vector

logger = logging.getLogger("uvicorn.error")


def make_scope(model: str, system: str | None) -> str:
    """Answers may only be shared inside one scope: same model and same system prompt."""
    return hashlib.sha256(json.dumps([model, system or ""]).encode()).hexdigest()


@dataclass(frozen=True)
class Match:
    """The closest stored question. Close does not mean it is close enough to use."""

    answer: CachedAnswer
    similarity: float


class SemanticCache:
    def __init__(
        self,
        redis: Redis,
        embedder: Embedder,
        ttl_seconds: int,
        threshold: float,
        namespace: str = "semantic:v1",
    ) -> None:
        self.redis = redis
        self.embedder = embedder
        self.ttl_seconds = ttl_seconds
        self.threshold = threshold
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

    def accepts(self, match: Match) -> bool:
        return match.similarity >= self.threshold

    async def find_closest(self, vector: Vector, scope: str) -> Match | None:
        # Read it as: keep entries in this scope, then take the 1 nearest neighbour (KNN 1).
        query = (
            Query(f"(@scope:{{{scope}}})=>[KNN 1 @vector $vector AS distance]")
            .return_fields("answer", "distance")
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
            answer = CachedAnswer.model_validate_json(document.answer)
        except (AttributeError, ValidationError):
            # The entry expired during the search, or it is damaged.
            return None
        # Redis returns a distance: 0 means identical. Similarity is the opposite.
        return Match(answer=answer, similarity=1 - float(document.distance))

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
