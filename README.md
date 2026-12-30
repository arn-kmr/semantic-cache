# Semantic Cache Gateway

[![CI](https://github.com/arn-kmr/semantic-cache/actions/workflows/ci.yml/badge.svg)](https://github.com/arn-kmr/semantic-cache/actions/workflows/ci.yml)

A gateway in front of an LLM API. It recognises questions that **mean the same**, reuses the saved answer, and avoids
paying for the LLM call again.

Finding similar questions is easy. The hard part is **not returning a wrong answer**: "How do I convert USD to INR?" and
"How do I convert INR to USD?" are 99% similar for an embedding model, but need opposite answers. A second model checks
every match before an answer is reused.

![The demo page: a 99% similar question is rejected by the verifier](docs/demo.png)

## Results

1,500 real Quora questions, asked by 40 users at once. None of them were used for tuning.

| Version | LLM calls | Avoided | Average wait | Answers judged wrong |
|---|---|---|---|---|
| No cache | 1500 | 0% | 830 ms | 0 |
| Exact cache | 551 | 63.3% | 333 ms | 0 |
| + semantic cache | 536 | 64.3% | 337 ms | 0.20% |
| **+ verifier (full version)** | **512** | **65.9%** | **349 ms** | **0.33%** |

![What each cache layer adds](loadtest/results/comparison.png)

**How to read this:**

- The popularity of the questions is simulated (Zipf), and so is the LLM (0.8 s per call). With other popularity, between 54% and 80% of the
  calls were avoided.
- **Most of the saving comes from the exact cache.** The semantic part saves another 7% of the remaining calls and does not lower the average
  wait. It is worth it when calls are expensive and people type freely.
- On 5,000 separate Quora pairs, 91% of the accepted matches were labelled as the same question. The obvious first guess, similarity above 0.90 without a verifier, reached 75%.

## Run it

You need [Docker](https://docs.docker.com/get-docker/) and about 1 GB of free memory.

```sh
git clone https://github.com/arn-kmr/semantic-cache.git
cd semantic-cache
docker compose --profile app up -d --build --wait
```

Open http://127.0.0.1:8000. The first build takes a few minutes. No API key is needed, because the LLM is simulated by default.

```sh
curl http://127.0.0.1:8000/v1/chat -H "Content-Type: application/json" -d '{"prompt": "How do I improve at drawing?"}'
```

## How it works

```mermaid
flowchart TD
    A[Question] --> P{Safe to cache?}
    P -- "No: personal, time-sensitive, creative" --> L[LLM]
    P -- Yes --> E{1. Same text?}
    E -- Yes --> R[Answer]
    E -- No --> S{2. Similar meaning?<br/>embedding + vector search}
    S -- No --> F[Single-flight]
    S -- Yes --> V{3. Verifier:<br/>really the same?}
    V -- Yes --> R
    V -- No --> F
    F --> L
    L --> R
```

| Part | What it does |
|---|---|
| Exact cache | Redis lookup by hash, about 2 ms |
| Semantic cache | `bge-small-en-v1.5` embeddings and Redis vector search |
| Verifier | A cross-encoder reads both questions together. Both directions must agree |
| Policy | Personal, time-sensitive, creative and safety questions are never cached |
| Isolation | Each customer has an API key and only sees their own answers |
| Invalidation | One call makes all old answers of a topic unreachable |
| Single-flight | 100 equal questions at once make 1 LLM call |
| Circuit breaker | If Redis fails, requests go to the LLM without waiting for timeouts |
| Monitoring | Prometheus and Grafana: hit rate, latency, savings |

Both models run locally on the CPU.

### When Redis goes down

The hit rate falls to 0%, users still get answers, and the cache recovers by itself:

![Grafana dashboard during a Redis outage](docs/dashboard-redis-outage.png)

## API

| Route | Purpose |
|---|---|
| `POST /v1/chat` | Ask a question. Optional: `system`, `topic`, `use_cache` |
| `DELETE /v1/cache?topic=...` | Forget the answers of one topic, or all of your answers |
| `GET /health` | Status of the API and Redis |
| `GET /metrics` | Numbers for Prometheus |
| `GET /docs` | Interactive documentation |

## Settings

Copy `.env.example` to `.env`. The most important ones:

| Setting | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `mock` | `claude` makes real, paid calls to Claude Haiku 5.5 and needs `ANTHROPIC_API_KEY` |
| `API_KEYS` | empty | `{"acme": "secret-1"}`. Set this before you use a paid LLM on a public server |
| `METRICS_ENABLED` | `true` | Use `false` on a public server, because `/metrics` has no password |

## Development

```sh
docker compose up -d --wait                          # only Redis
uv run uvicorn app.main:app --reload                 # the API
uv run --all-groups pytest                           # the tests
docker compose --profile monitoring up -d --wait     # Prometheus and Grafana (port 3001)
uv run --group eval python -m evaluation.verifier    # repeat the threshold tuning
uv run --group eval python -m loadtest.compare       # repeat the results above
```

## Limits

- The Claude provider is tested with the official SDK against a simulated network, not yet with real calls.
- The verifier needs the CPU: one process handles about 40 semantic hits per second, and about 550 exact hits.
- The policy uses simple English patterns and misses some personal questions. Apps should send `"use_cache": false` when they know better.
- There is no rate limit yet.

More: [ROADMAP.md](ROADMAP.md) explains the architecture and the steps in which it was built.
