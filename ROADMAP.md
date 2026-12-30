# Semantic Cache Gateway: Architecture and Roadmap

## 1. Problem

Users ask the same thing in different words. A normal cache matches exact text, so
"How do I reset my password?" and "I forgot my password, what now?" are two paid LLM calls.
A semantic cache compares meaning and reuses the first answer.

**The hard part is not finding similar questions. It is avoiding wrong answers.**
"How do I *enable* 2FA?" and "How do I *disable* 2FA?" have very similar embeddings.
A naive cache can return the wrong answer, fast. This project measures and reduces that risk.

## 2. Architecture

```mermaid
flowchart TD
    A[Client app] --> B[FastAPI gateway]
    B --> C{Safe to cache?}
    C -- No --> L[LLM provider]
    C -- Yes --> D{L1: exact match}
    D -- Hit --> R[Return response]
    D -- Miss --> E[Create embedding]
    E --> F{L2: vector search<br/>within the same scope}
    F -- No close match --> S[Single-flight lock]
    F -- Candidate --> V{L3: verifier<br/>same meaning?}
    V -- Accept --> R
    V -- Reject --> S
    S --> L
    L --> W[Store response + embedding + TTL]
    W --> R
    B -.metrics.-> P[Prometheus] --> G[Grafana]
```

| Component | Job |
|---|---|
| Cacheability policy | Skips personal, real-time or creative requests |
| L1 exact cache | Hash lookup, cheapest path |
| L2 semantic cache | Embedding + nearest-neighbour search |
| L3 verifier | Second check that catches near-miss questions |
| Scope | Keeps tenants, models and system prompts apart |
| Single-flight | 100 identical simultaneous misses make 1 LLM call |
| Metrics | Hit rate, latency, cost, false hits |

If Redis or the embedding model fails, the request goes straight to the LLM (fail open).

## 3. Tech stack

| Need | Choice | Why |
|---|---|---|
| Language | Python 3.12 managed by `uv` | Broad ML library support, reproducible installs |
| API | FastAPI + Pydantic | Async, typed, automatic API docs |
| Cache + vector search | Redis 8 (Docker) | Key-value, TTL and vector search in one system |
| Embeddings | `bge-small-en-v1.5`, run locally | Free, small, works on CPU |
| Verifier | Cross-encoder, run locally | More accurate than comparing embeddings alone |
| LLM | Provider interface: mock + Claude Haiku 5.5 | Mock makes development and tests free |
| Metrics | Prometheus + Grafana | Common production monitoring stack |
| Evaluation data | Quora Question Pairs, PAWS, own hard cases | Labelled same/different question pairs |
| Load test | Own asyncio script | Sends the same questions to every version and checks if answers are right |
| Quality | pytest, ruff, GitHub Actions | Tests and CI |

Left out on purpose: LangChain (hides what you need to explain), Kubernetes, a separate vector database.

## 4. Metrics

| Metric | Formula |
|---|---|
| Hit rate | (L1 hits + L2 hits) / all requests |
| Precision | correct hits / all hits |
| False-hit rate | wrong hits / all hits |
| Recall | correct hits / requests that could have been hits |
| Latency | p50, p95, p99, separately for hits and misses |
| Net savings | avoided LLM cost - cost of running the cache |
| Miss overhead | time the cache adds when it does not hit |

Hit rate alone is misleading: a cache that accepts everything has a high hit rate and wrong answers.

## 5. Roadmap

### Phase A: Foundation
| Patch | Build | Concepts | Done when |
|---|---|---|---|
| 0 | Project setup, FastAPI skeleton, Redis in Docker | Project structure, async, containers | `/health` reports API and Redis up |
| 1 | LLM gateway with mock and real provider | Tokens, pricing, provider abstraction | Each call reports tokens, cost, latency |
| 2 | L1 exact cache | Hashing, normalisation, cache-aside, TTL | Repeat question skips the LLM |

### Phase B: Semantic core
| Patch | Build | Concepts | Done when |
|---|---|---|---|
| 3 | Embedding service | Vectors, cosine similarity, batching | Can score any two questions |
| 4 | L2 semantic cache | KNN, HNSW vs flat index, threshold | Paraphrase returns the cached answer |

### Phase C: Correctness (the standout part)
| Patch | Build | Concepts | Done when |
|---|---|---|---|
| 5 | Evaluation + threshold tuning | Precision, recall, train/test split | Threshold chosen from data, with a chart |
| 6 | L3 verifier | Bi-encoder vs cross-encoder, negation, numbers | Fewer false hits, measured against patch 5 |
| 7 | Scoping, policy, invalidation | Multi-tenancy, privacy, stale data | Tests prove tenants cannot share answers |

### Phase D: Production
| Patch | Build | Concepts | Done when |
|---|---|---|---|
| 8 | Single-flight, timeouts, fail-open | Cache stampede, graceful degradation | Works with Redis stopped |
| 9 | Prometheus + Grafana dashboard | Counters, histograms, percentiles | Live hit rate, latency and savings |
| 10 | Load test and comparison | Zipf traffic, ablation study | Table: no cache vs L1 vs L1+L2 vs L1+L2+L3 |
| 11 | CI, README, demo page | Packaging and presentation | A stranger can run it with one command |

## 6. How each patch works

1. Concept explained in simple words, before any code.
2. Code built in small pieces, with tests.
3. You run it and see it work.
4. `LEARNING.md` gets a new section: what was built, how it works, concepts,
   design decisions and trade-offs, interview questions with answers.
5. You answer 3 questions in your own words. Then git commit and next patch.

## 7. Folder structure

```
semantic-cache/
  app/
    main.py          FastAPI routes
    config.py        settings
    providers/       mock and real LLM clients
    cache/           exact, semantic, verifier, policy
    embeddings/      embedding service
    metrics/         cost and Prometheus metrics
  evaluation/        datasets, threshold tuning, results
  loadtest/          traffic, comparison and results
  tests/
  monitoring/        Prometheus and Grafana config
  docker-compose.yml
  ROADMAP.md         this file
  LEARNING.md        notes and interview Q&A, one section per patch
```

## 8. Resume bullet (fill in only with measured numbers)

> Built a multi-tier semantic caching gateway for LLM APIs (FastAPI, Redis vector search,
> cross-encoder verification) that cut LLM cost by __% and p95 latency by __% at a __% hit rate
> on simulated traffic, and reduced false cache hits from __% to __%.

## Status

- [x] Patch 0: project setup, FastAPI, Redis
- [x] Patch 1: LLM gateway with cost and latency tracking
- [x] Patch 2: L1 exact cache
- [x] Patch 3: embeddings and similarity
- [x] Patch 4: L2 semantic cache
- [x] Patch 5: evaluation and threshold tuning (0.90 -> 0.975)
- [x] Patch 6: L3 verifier
- [x] Patch 7: scoping, policy and invalidation
- [x] Patch 8: single-flight, circuit breaker, deadline
- [x] Patch 9: Prometheus and Grafana
- [x] Patch 10: load test and comparison
- [ ] Patch 11: CI, README and demo page
