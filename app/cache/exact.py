"""L1 cache: reuse an answer when the same question is asked again."""

import hashlib
import json
import logging
import unicodedata

from pydantic import BaseModel, ValidationError
from redis.asyncio import Redis
from redis.exceptions import RedisError

logger = logging.getLogger("uvicorn.error")

# Change the version when the stored format or the LLM settings change.
# Old entries are then never read again, and expire by themselves.
KEY_PREFIX = "exact:v2:"


class CacheUnavailable(Exception):
    """Redis could not be reached. The caller should carry on without the cache."""


class CachedAnswer(BaseModel):
    """What we store in Redis. Token counts let us work out the savings on a hit."""

    text: str
    model: str
    stop_reason: str
    input_tokens: int
    output_tokens: int


def normalize(prompt: str) -> str:
    """Remove differences that cannot change the meaning.

    We keep upper and lower case ("US" is not "us"), and we keep the inner spacing
    of multi-line prompts, because in Python code indentation has a meaning.
    """
    # The same character can be stored in different ways, for example "é". Pick one.
    prompt = unicodedata.normalize("NFC", prompt).strip()
    if "\n" in prompt:
        return prompt
    return " ".join(prompt.split())


def make_key(prompt: str, scope: str) -> str:
    """Build a short, fixed-length key. The scope covers everything besides the prompt."""
    # JSON keeps the parts separate. Simply joining them would make
    # ("ab", "c") and ("a", "bc") look the same.
    parts = json.dumps([scope, normalize(prompt)])
    return KEY_PREFIX + hashlib.sha256(parts.encode()).hexdigest()


class ExactCache:
    def __init__(self, redis: Redis, ttl_seconds: int) -> None:
        self.redis = redis
        self.ttl_seconds = ttl_seconds

    async def get(self, key: str) -> CachedAnswer | None:
        try:
            raw = await self.redis.get(key)
        except (RedisError, OSError) as error:
            raise CacheUnavailable(f"{type(error).__name__}: {error}") from error
        if raw is None:
            return None
        try:
            return CachedAnswer.model_validate_json(raw)
        except ValidationError:
            # A damaged entry is a miss. The new answer will replace it.
            logger.warning("Ignoring an unreadable cache entry: %s", key)
            return None

    async def set(
        self, key: str, answer: CachedAnswer, ttl_ms: int | None = None
    ) -> None:
        try:
            # px= saves the value and its expiry in one step, so no entry can live forever.
            ttl_ms = ttl_ms or self.ttl_seconds * 1000
            await self.redis.set(key, answer.model_dump_json(), px=ttl_ms)
        except (RedisError, OSError) as error:
            raise CacheUnavailable(f"{type(error).__name__}: {error}") from error
