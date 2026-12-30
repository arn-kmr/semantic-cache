"""The numbers we publish at /metrics. Prometheus collects them every few seconds.

No customer names, questions or topics here: every new label value creates a new time series
in Prometheus, and this page must not reveal private data.
"""

from typing import get_args

from prometheus_client import Counter, Gauge, Histogram

from app.cache.policy import RULES
from app.schemas import CacheStatus

# Upper limits in seconds. Close together where our answers are: 1-100 ms for the cache and
# 0.2-10 s for the LLM. Percentiles are only as exact as these steps.
BUCKETS = (
    0.001, 0.002, 0.003, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1,
    0.2, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10, 30, 60,
)  # fmt: skip

REQUESTS = Counter("chat_requests", "Chat requests by result", ["status"])
LATENCY = Histogram(
    "chat_latency_seconds", "Time until the answer", ["status"], buckets=BUCKETS
)
BYPASSES = Counter("cache_bypasses", "Questions that skipped the cache", ["reason"])
STAGE = Histogram("stage_seconds", "Time spent in one step", ["stage"], buckets=BUCKETS)
VERIFICATIONS = Counter("verifications", "Decisions of the verifier", ["result"])
TOKENS = Counter("llm_tokens", "Tokens we paid for", ["type"])
COST = Counter("llm_cost_usd", "Money spent on the LLM in US dollars")
SAVED = Counter("cache_saved_usd", "LLM cost avoided by the cache in US dollars")
REDIS_PAUSED = Gauge("redis_paused", "1 while the circuit breaker refuses to use Redis")

# Create every series now, with the value 0. Otherwise a series first appears with its first
# event, and Prometheus cannot see the step from "nothing" to 1.
for status in (*get_args(CacheStatus), "error"):
    REQUESTS.labels(status)
    LATENCY.labels(status)
for reason in (*RULES, "client"):
    BYPASSES.labels(reason)
for stage in ("exact", "embed", "search", "verify", "llm"):
    STAGE.labels(stage)
for result in ("accepted", "rejected"):
    VERIFICATIONS.labels(result)
for kind in ("input", "output"):
    TOKENS.labels(kind)
