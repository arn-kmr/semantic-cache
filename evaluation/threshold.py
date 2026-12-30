"""Choose the similarity threshold from data instead of guessing.

Run: uv run --group eval python -m evaluation.threshold     (takes about a minute)

1. Tune: find the threshold on one half of the Quora sample.
2. Test: report the result on the other half, which played no part in the choice.
3. Stress: check the same threshold on tricky sentences and on our own hard pairs.
"""

import asyncio
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from app.cache.exact import normalize
from app.config import get_settings
from app.embeddings.service import Embedder
from evaluation.chart import draw_threshold_chart
from evaluation.datasets import Pair, load_hard_pairs, load_paws, load_quora
from evaluation.scoring import Score, choose_threshold, confidence_interval, score_at

RESULTS = Path(__file__).parent / "results"
TARGET_PRECISION = 0.90
THRESHOLDS = np.round(np.arange(0.80, 0.9951, 0.005), 3)


def similarities(embedder: Embedder, pairs: list[Pair]) -> np.ndarray:
    # Clean the text exactly as the cache does, so we test what really runs.
    texts = [normalize(text) for pair in pairs for text in (pair.a, pair.b)]
    vectors = np.array(asyncio.run(embedder.embed(texts)))
    # Vectors have length 1, so the dot product is the cosine similarity.
    return (vectors[0::2] * vectors[1::2]).sum(axis=1)


def show(name: str, score: Score) -> None:
    low, high = confidence_interval(score.hits - score.wrong_hits, score.hits)
    print(
        f"  {name:14} threshold {score.threshold:.3f}  hits {score.hits:5}"
        f"  wrong {score.wrong_hits:5}  precision {score.precision:6.1%}"
        f" ({low:.0%}-{high:.0%})  recall {score.recall:6.1%}"
    )


def main() -> None:
    settings = get_settings()
    embedder = Embedder(settings.embedding_model, settings.embedding_cache_dir)
    tune, test = load_quora(5_000, 5_000)
    data = {
        "quora_tune": tune,
        "quora_test": test,
        "paws": load_paws(1_000),
        "hard_pairs": load_hard_pairs(),
    }

    curves: dict[str, list[Score]] = {}
    for name, pairs in data.items():
        print(f"Scoring {len(pairs)} pairs: {name}")
        same = np.array([pair.same for pair in pairs])
        values = similarities(embedder, pairs)
        curves[name] = [score_at(values, same, t) for t in THRESHOLDS]

    print("\nLowest threshold for each precision target (tuning half):")
    for target in (0.75, 0.80, 0.85, 0.90, 0.95):
        found = choose_threshold(curves["quora_tune"], target)
        print(f"  {target:.0%}: ", end="")
        print(
            f"{found.threshold:.3f}, recall {found.recall:.1%}"
            if found
            else "not reachable"
        )

    chosen = choose_threshold(curves["quora_tune"], TARGET_PRECISION)
    if chosen is None:
        raise SystemExit(f"No threshold reaches {TARGET_PRECISION:.0%} precision")

    index = [s.threshold for s in curves["quora_tune"]].index(chosen.threshold)
    before = [s.threshold for s in curves["quora_tune"]].index(0.9)
    for title, position in (("Old guess", before), ("Chosen from data", index)):
        print(f"\n{title}:")
        for name, curve in curves.items():
            show(name, curve[position])

    RESULTS.mkdir(exist_ok=True)
    report = {
        "embedding_model": settings.embedding_model,
        "target_precision": TARGET_PRECISION,
        "chosen_threshold": chosen.threshold,
        "pairs": {name: len(pairs) for name, pairs in data.items()},
        "curves": {name: [asdict(s) for s in curve] for name, curve in curves.items()},
    }
    (RESULTS / "threshold.json").write_text(
        json.dumps(report, indent=1), encoding="utf-8"
    )
    draw_threshold_chart(
        curves["quora_test"],
        curves["paws"],
        chosen.threshold,
        RESULTS / "threshold.png",
    )
    print(f"\nSaved threshold.json and threshold.png in {RESULTS}")


if __name__ == "__main__":
    main()
