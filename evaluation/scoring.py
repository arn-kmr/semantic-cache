"""How good are the cache's decisions? Pure maths, no models and no files."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Score:
    threshold: float
    hits: int
    wrong_hits: int
    precision: float  # of the hits, how many were right
    recall: float  # of the pairs with the same meaning, how many became hits
    false_hit_rate: float  # of the hits, how many were wrong = 1 - precision


def score_at(similarities: np.ndarray, same: np.ndarray, threshold: float) -> Score:
    hit = similarities >= threshold
    hits = int(hit.sum())
    right = int((hit & same).sum())
    # Without any hit there is no wrong answer, so precision counts as 1.
    precision = right / hits if hits else 1.0
    return Score(
        threshold=round(float(threshold), 3),
        hits=hits,
        wrong_hits=hits - right,
        precision=precision,
        recall=right / int(same.sum()),
        false_hit_rate=1 - precision,
    )


def choose_threshold(
    scores: list[Score], target: float, min_hits: int = 100
) -> Score | None:
    """The lowest threshold from which precision stays at or above the target.

    Lower means more hits, so we stop as soon as the target is broken. Thresholds with
    fewer than `min_hits` are ignored: with 50 hits, precision can be 9 points off by luck.
    """
    chosen = None
    for score in sorted(scores, key=lambda s: s.threshold, reverse=True):
        if score.hits < min_hits:
            continue
        if score.precision < target:
            break
        chosen = score
    return chosen


def confidence_interval(right: int, total: int) -> tuple[float, float]:
    """95% Wilson interval: the range where the true rate probably lies."""
    if total == 0:
        return 0.0, 1.0
    z = 1.96
    rate = right / total
    centre = rate + z * z / (2 * total)
    spread = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total))
    bottom = 1 + z * z / total
    return (centre - spread) / bottom, (centre + spread) / bottom
