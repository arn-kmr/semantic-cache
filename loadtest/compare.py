"""The main result of the project: the same traffic against four versions of the gateway.

Run: uv run --group eval python -m loadtest.compare          (about 5 minutes)

It starts its own server on port 8011, always with the free mock LLM. The versions run one
after another. At the same time they would slow each other down and spoil the latencies.
"""

import argparse
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from collections import Counter
from contextlib import contextmanager
from itertools import islice
from pathlib import Path

import httpx2
import numpy as np

from loadtest.chart import draw_comparison
from loadtest.traffic import (
    Judge,
    Request,
    build_trace,
    describe,
    load_own_words,
    load_repeated,
)

PORT = 8011
URL = f"http://127.0.0.1:{PORT}"
RESULTS = Path(__file__).parent / "results"
LLM_SECONDS = 0.8

NO_CACHE, EXACT = "No cache", "Exact cache"
SEMANTIC, FULL = "Exact + semantic", "Exact + semantic + verifier"
VERSIONS = {  # settings of the server
    NO_CACHE: {"SEMANTIC_CACHE_ENABLED": "false"},
    EXACT: {"SEMANTIC_CACHE_ENABLED": "false"},
    SEMANTIC: {"VERIFIER_ENABLED": "false"},
    FULL: {},
}


@contextmanager
def server(settings: dict[str, str], keys: list[str]):
    env = {
        **os.environ,
        "LLM_PROVIDER": "mock",
        "MOCK_LATENCY_SECONDS": str(LLM_SECONDS),
        # Every run gets its own tenant, so every run starts with an empty cache.
        "API_KEYS": json.dumps({f"loadtest-{key}": key for key in keys}),
        "CACHE_TTL_SECONDS": "900",
        **settings,
    }
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app", "--port", str(PORT)],
            env=env, stdout=log, stderr=log,
        )  # fmt: skip
        try:
            for _ in range(240):
                if process.poll() is not None:
                    raise RuntimeError(f"The server stopped. Is port {PORT} in use?")
                try:
                    if httpx2.get(f"{URL}/health").json()["redis"] == "up":
                        break
                    raise RuntimeError("Redis is not running")
                except httpx2.TransportError:
                    time.sleep(0.25)
            else:
                raise RuntimeError("The server did not start")
            yield
        finally:
            process.terminate()
            process.wait()


async def replay(trace: list[Request], key: str, users: int, use_cache: bool = True):
    """Each user sends a question, waits for the answer and takes the next question."""
    queue = iter(trace)
    results = []
    async with httpx2.AsyncClient(
        base_url=URL,
        timeout=60,
        headers={"X-API-Key": key},
        limits=httpx2.Limits(max_connections=users),
    ) as client:

        async def user() -> None:
            for request in queue:
                body = {
                    "prompt": request.question,
                    "use_cache": use_cache,
                    "topic": request.topic,
                }
                started = time.perf_counter()
                response = await client.post("/v1/chat", json=body)
                seconds = time.perf_counter() - started  # what the user really waits
                response.raise_for_status()
                results.append((request, response.json(), seconds))

        started = time.perf_counter()
        await asyncio.gather(*[user() for _ in range(users)])
    return results, time.perf_counter() - started


def summarise(results, seconds: float, judge: Judge) -> dict:
    status = Counter(answer["cache_status"] for _, answer, _ in results)
    if status["unavailable"]:
        raise RuntimeError("Redis failed during the test, so the result is useless")
    total = len(results)
    latency = np.array([s for _, _, s in results]) * 1000
    wrong = [
        {"asked": request.question, "answered": judge.source(answer["answer"])}
        for request, answer, _ in results
        if not judge.is_right(request, answer["answer"])
    ]
    llm_calls = status["miss"] + status["bypass"]
    return {
        "status": dict(status),
        "hit_rate": (status["exact_hit"] + status["semantic_hit"]) / total,
        "llm_calls": llm_calls,
        "llm_calls_avoided": 1 - llm_calls / total,
        "cost_usd": sum(answer["cost_usd"] for _, answer, _ in results),
        "latency_ms": {
            "mean": float(latency.mean()),
            **{f"p{p}": float(np.percentile(latency, p)) for p in (50, 95, 99)},
        },
        "wrong_answers": len(wrong),
        "wrong_share": len(wrong) / total,
        "requests_per_second": total / seconds,
        "wrong_examples": [dict(t) for t in sorted({tuple(w.items()) for w in wrong})],
    }


def show(name: str, r: dict) -> None:
    ms = r["latency_ms"]
    print(
        f"{name:38} hit rate {r['hit_rate']:6.1%} | LLM calls {r['llm_calls']:5}"
        f" (-{r['llm_calls_avoided']:.1%}) | mean {ms['mean']:4.0f} p50 {ms['p50']:4.0f}"
        f" p95 {ms['p95']:4.0f} ms | wrong {r['wrong_share']:.2%} | {r['status']}",
        flush=True,
    )


def capacity(key: str) -> dict:
    """How much can one server process do if the LLM is never needed?"""
    # One topic per request. Otherwise equal questions at the same time would share the work,
    # and we would measure single-flight instead of the semantic cache.
    topics = [f"t{i}" for i in range(500)]
    stored = [Request("How can I improve my drawing?", 0, topic) for topic in topics]
    reworded = [Request("How do I improve at drawing?", 0, topic) for topic in topics]
    asyncio.run(replay(stored, key, 40))
    report = {}
    unused = iter(reworded)  # a wording is only a semantic hit the first time
    for name in ("exact_hit", "semantic_hit"):
        for users, count in ((1, 50), (8, 150), (32, 300)):
            sample = stored * 3 if name == "exact_hit" else list(islice(unused, count))
            results, seconds = asyncio.run(replay(sample, key, users))
            statuses = {answer["cache_status"] for _, answer, _ in results}
            if statuses != {name}:
                raise RuntimeError(f"Expected only {name}, got {statuses}")
            ms = np.array([s for _, _, s in results]) * 1000
            row = {
                "requests_per_second": len(sample) / seconds,
                "p50_ms": float(np.percentile(ms, 50)),
                "p95_ms": float(np.percentile(ms, 95)),
            }
            report[f"{name}, {users} users"] = row
            print(f"{name:13} {users:3} users: {row['requests_per_second']:6.0f} requests/s"
                  f"  p50 {row['p50_ms']:.1f} ms  p95 {row['p95_ms']:.1f} ms", flush=True)  # fmt: skip
    return report


def save(report: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    text = json.dumps(report, indent=1, ensure_ascii=False) + "\n"
    (RESULTS / "comparison.json").write_text(text, encoding="utf-8", newline="\n")
    draw_comparison(report, RESULTS / "comparison.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=1_500)
    parser.add_argument("--users", type=int, default=40)
    options = parser.parse_args()

    traffic = {"repeated": load_repeated(700), "own_words": load_own_words(300)}
    judges = {kind: Judge(groups) for kind, groups in traffic.items()}
    traces = {
        kind: build_trace(g, options.requests, 1.0) for kind, g in traffic.items()
    }
    report = {
        "setup": {**vars(options), "zipf_exponent": 1.0, "llm_seconds": LLM_SECONDS},
        "traffic": {kind: describe(trace) for kind, trace in traces.items()},
        "versions": {kind: {} for kind in traffic},
        "own_words_other_popularity": {},
    }
    print(json.dumps(report["traffic"], indent=1), flush=True)

    for name, settings in VERSIONS.items():
        keys = [uuid.uuid4().hex for _ in range(5)]
        with server(settings, keys):
            # Load everything once, so the start does not count.
            asyncio.run(
                replay([Request("Warm up", 0), Request("Warm-up?", 0)], keys[4], 1)
            )
            for kind, key in zip(traces, keys, strict=False):
                results = asyncio.run(
                    replay(traces[kind], key, options.users, name != NO_CACHE)
                )
                report["versions"][kind][name] = row = summarise(*results, judges[kind])
                show(f"{kind}: {name}", row)
            if name == FULL:
                for key, exponent in zip(keys[2:4], (0.7, 1.3), strict=True):
                    other = build_trace(
                        traffic["own_words"], options.requests, exponent
                    )
                    results = asyncio.run(replay(other, key, options.users))
                    row = summarise(*results, judges["own_words"])
                    del row["wrong_examples"]
                    report["own_words_other_popularity"][str(exponent)] = {
                        **describe(other),
                        **row,
                    }
                    show(f"own_words, Zipf {exponent}", row)
                save(report)
                report["capacity"] = capacity(keys[4])

    save(report)
    print(f"Saved {RESULTS}")


if __name__ == "__main__":
    main()
