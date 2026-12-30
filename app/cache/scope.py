"""Who may share an answer with whom, and how to make old answers disappear."""

import hashlib
import json

from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.cache.exact import CacheUnavailable


def make_scope(
    tenant: str, topic: str | None, model: str, system: str | None, generation: str
) -> str:
    """Answers are only shared inside one scope. A change in any part gives another scope."""
    parts = json.dumps([tenant, topic, model, system or "", generation])
    return hashlib.sha256(parts.encode()).hexdigest()


class Generations:
    """A counter per tenant and per topic. Raising it makes all older answers unreachable.

    Nothing has to be searched or deleted: old entries belong to an old scope, are never
    found again, and disappear when their TTL ends.
    """

    def __init__(self, redis: Redis) -> None:
        self.redis = redis

    @staticmethod
    def _key(tenant: str, topic: str | None) -> str:
        # JSON keeps names apart that contain a separator themselves.
        return "generation:" + json.dumps([tenant, topic])

    async def current(self, tenant: str, topic: str | None) -> str:
        """The tenant's counter and the topic's counter, for example "2.0"."""
        try:
            values = await self.redis.mget(
                self._key(tenant, None), self._key(tenant, topic)
            )
        except (RedisError, OSError) as error:
            raise CacheUnavailable(f"{type(error).__name__}: {error}") from error
        return ".".join(value or "0" for value in values)

    async def invalidate(self, tenant: str, topic: str | None) -> None:
        """Forget the answers of one topic, or of the whole tenant if topic is None."""
        try:
            # INCR is atomic: two calls at the same time cannot overwrite each other.
            await self.redis.incr(self._key(tenant, topic))
        except (RedisError, OSError) as error:
            raise CacheUnavailable(f"{type(error).__name__}: {error}") from error
