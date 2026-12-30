"""Two protections for busy or broken moments. They know nothing about caches or LLMs."""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager

logger = logging.getLogger("uvicorn.error")


class SingleFlight[T]:
    """When many callers want the same thing at the same time, do the work once.

    The first caller starts the work. The others wait for its result.
    """

    def __init__(self) -> None:
        self._running: dict[str, asyncio.Task[T]] = {}

    async def run(self, key: str, work: Callable[[], Awaitable[T]]) -> tuple[T, bool]:
        """Return the result, and whether we only joined work started by another caller."""
        # There is no await between the check and the entry, so no other request can
        # get in between them. asyncio only switches tasks at an await.
        task = self._running.get(key)
        joined = task is not None
        if task is None:
            task = asyncio.ensure_future(work())
            self._running[key] = task
            task.add_done_callback(lambda done: self._finish(key, done))
        # shield: if this caller disconnects, the work goes on for the others.
        return await asyncio.shield(task), joined

    def _finish(self, key: str, task: asyncio.Task[T]) -> None:
        del self._running[key]
        if not task.cancelled():
            # Look at the error once. Otherwise Python complains when all callers have left.
            task.exception()


class CircuitOpen(Exception):
    """The service failed repeatedly, so we do not even try."""


class CircuitBreaker:
    """Stop calling a broken service for a while, like a fuse in a house.

    Closed: calls go through. After several failures in a row it opens: calls are refused at
    once. After a pause, one call may try. Success closes it, failure starts a new pause.
    """

    def __init__(
        self,
        name: str,
        max_failures: int,
        pause_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.name = name
        self.max_failures = max_failures
        self.pause_seconds = pause_seconds
        self.clock = clock
        self.failures = 0
        self.open_until: float | None = None

    @contextmanager
    def guard(self, failure: type[Exception]) -> Iterator[None]:
        """Wrap a call. Only errors of the type `failure` count against the service."""
        if self.open_until is not None:
            if self.clock() < self.open_until:
                raise CircuitOpen(self.name)
            # The pause is over. This caller tries, and the others keep waiting meanwhile.
            self.open_until = self.clock() + self.pause_seconds
        try:
            yield
        except failure:
            self.failures += 1
            if self.failures >= self.max_failures:
                if self.open_until is None:
                    logger.error("%s keeps failing, pausing its use", self.name)
                self.open_until = self.clock() + self.pause_seconds
            raise
        else:
            if self.open_until is not None:
                logger.info("%s works again", self.name)
            self.failures = 0
            self.open_until = None
