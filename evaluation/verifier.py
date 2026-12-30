"""Does the verifier help? Choose both thresholds from data and compare.

Run: uv run --group eval python -m evaluation.verifier     (takes a few minutes)

Tuning uses only the Quora tuning half. Everything else is reported, never used to choose.
"""

import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from app.cache.exact import normalize
from app.cache.verifier import Verifier
from app.config import get_settings
from app.embeddings.service import Embedder
from evaluation.datasets import (
    Pair,
    load_hard_pairs,
    load_medical,
    load_paws,
    load_quora,
)
from evaluation.scoring import confidence_interval
from evaluation.threshold import RESULTS, TARGET_PRECISION, similarities

LOWEST_SIMILARITY = (
    0.80  # The verifier only looks at pairs above this, which saves time.
)
SIMILARITIES = np.round(np.arange(LOWEST_SIMILARITY, 0.981, 0.01), 3)
VERIFICATIONS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
STRICT_SIMILARITY = 0.975  # Patch 5: the best we could do without a verifier.
BATCH = 16


def verifications(
    verifier: Verifier, pairs: list[Pair], similarity: np.ndarray
) -> np.ndarray:
    scores = np.zeros(len(pairs))
    todo = [i for i in range(len(pairs)) if similarity[i] >= LOWEST_SIMILARITY]
    # Texts of a similar length together: less padding, less wasted work.
    todo.sort(key=lambda i: len(pairs[i].a) + len(pairs[i].b))
    batches = [todo[i : i + BATCH] for i in range(0, len(todo), BATCH)]

    def run(batch: list[int]) -> None:
        texts = [(normalize(pairs[i].a), normalize(pairs[i].b)) for i in batch]
        scores[batch] = verifier.score_pairs(texts)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(run, batches))
    return scores


def measure(hit: np.ndarray, same: np.ndarray) -> dict:
    hits, right = int(hit.sum()), int((hit & same).sum())
    low, high = confidence_interval(right, hits)
    return {
        "hits": hits,
        "wrong_hits": hits - right,
        "precision": right / hits if hits else 1.0,
        "precision_low": low,
        "precision_high": high,
        "recall": right / int(same.sum()),
    }


def main() -> None:
    settings = get_settings()
    embedder = Embedder(settings.embedding_model, settings.embedding_cache_dir)
    verifier = Verifier(
        settings.verifier_model, settings.embedding_cache_dir, threads=1
    )
    tune, test = load_quora(5_000, 5_000)
    data = {
        "quora_tune": tune,
        "quora_test": test,
        "medical": load_medical(1_500),
        "paws": load_paws(1_000),
        "hard_pairs": load_hard_pairs(),
    }
    scored = {}
    for name, pairs in data.items():
        print(f"Scoring {len(pairs)} pairs: {name}", flush=True)
        similarity = similarities(embedder, pairs)
        scored[name] = (
            similarity,
            verifications(verifier, pairs, similarity),
            np.array([pair.same for pair in pairs]),
        )

    # Of all combinations that reach the target on the tuning half, take the best recall.
    similarity, verified, same = scored["quora_tune"]
    options = []
    for s, v in itertools.product(SIMILARITIES, VERIFICATIONS):
        result = measure((similarity >= s) & (verified >= v), same)
        if result["hits"] >= 100 and result["precision"] >= TARGET_PRECISION:
            options.append((result["recall"], float(s), float(v)))
    options.sort(reverse=True)
    print("\nBest combinations on the tuning half (recall, similarity, verification):")
    for recall, s, v in options[:6]:
        print(f"  {recall:.1%}  {s:.2f}  {v:.2f}")
    _, best_similarity, best_verification = options[0]

    report = {
        "embedding_model": settings.embedding_model,
        "verifier_model": settings.verifier_model,
        "target_precision": TARGET_PRECISION,
        "similarity_threshold": best_similarity,
        "verifier_threshold": best_verification,
        "results": {},
    }
    for name, (similarity, verified, same) in scored.items():
        rules = {
            "guess 0.90": similarity >= 0.90,
            "threshold only": similarity >= STRICT_SIMILARITY,
            "with verifier": (similarity >= best_similarity)
            & (verified >= best_verification),
        }
        print(f"\n{name}")
        report["results"][name] = {}
        for rule, hit in rules.items():
            r = report["results"][name][rule] = measure(hit, same)
            print(
                f"  {rule:15} hits {r['hits']:5}  wrong {r['wrong_hits']:4}"
                f"  precision {r['precision']:6.1%}"
                f" ({r['precision_low']:.0%}-{r['precision_high']:.0%})"
                f"  recall {r['recall']:6.1%}"
            )
    path = Path(RESULTS) / "verifier.json"
    path.write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    np.savez(
        RESULTS / "scores.npz",
        **{f"{n}_{i}": a for n, t in scored.items() for i, a in enumerate(t)},
    )
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
