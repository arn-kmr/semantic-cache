"""Send a mix of questions to a running server, to bring the dashboard to life.

Run: uv run python -m loadtest.demo_traffic --seconds 60
     uv run python -m loadtest.demo_traffic --same 20     (one question, 20 times at once)

The mix is invented for the demo. Do not quote its hit rate. Patch 10 does the real test.
"""

import argparse
import asyncio
import random
import time
from collections import Counter

import httpx2

GROUPS = [
    [
        "What is the best way to learn Python?",
        "What's the best way of learning Python?",
    ],
    ["What is the capital of France?", "Which city is France's capital?"],
    ["What is the difference between TCP and UDP?", "TCP vs UDP, how do they differ?"],
    ["How can I improve my drawing?", "How do I improve at drawing?"],
    ["How do I convert USD to INR?"],
    ["How do I convert INR to USD?"],  # the opposite: the verifier must reject it
]
SKIPPED = [
    "Where is my order?",
    "What is the weather in Delhi?",
    "Write a poem about rain",
]


def next_question() -> str:
    dice = random.random()
    if dice < 0.65:
        return random.choice(random.choice(GROUPS))
    if dice < 0.75:
        return random.choice(SKIPPED)
    return f"What does error code E{random.randrange(100_000)} mean?"


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--same", type=int, default=0)
    options = parser.parse_args()

    statuses: Counter[str] = Counter()
    async with httpx2.AsyncClient(base_url=options.url, timeout=60) as client:

        async def ask(question: str) -> dict:
            response = await client.post("/v1/chat", json={"prompt": question})
            response.raise_for_status()
            data = response.json()
            statuses[data["cache_status"]] += 1
            return data

        first = await ask(f"Is the server ready? ({random.randrange(10_000)})")
        if first["provider"] != "mock":
            raise SystemExit(
                "Stopped: the server uses a real LLM, so this would cost money."
            )
        statuses.clear()

        if options.same:
            question = f"What is single-flight? (test {random.randrange(10_000)})"
            await asyncio.gather(*[ask(question) for _ in range(options.same)])
        else:
            end = time.monotonic() + options.seconds

            async def user() -> None:
                while time.monotonic() < end:
                    await ask(next_question())
                    await asyncio.sleep(random.uniform(0.1, 0.6))

            await asyncio.gather(*[user() for _ in range(6)])
    print(dict(statuses.most_common()))


if __name__ == "__main__":
    asyncio.run(main())
