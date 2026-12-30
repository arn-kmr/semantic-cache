"""Build realistic traffic from real questions, and judge whether answers were right."""

import random
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import accumulate

from app.cache.exact import normalize
from evaluation.datasets import Pair, load_quora, load_quora_large

SEED = 7
# Patches 5 and 6 looked at the first 15,000 pairs. These are new to every threshold.
USED_PAIRS = 15_000
MOCK_PREFIX = "Mock answer to: "


@dataclass(frozen=True)
class Request:
    question: str
    intent: int  # questions with the same number mean the same
    topic: str | None = None


def group_by_meaning(pairs: Iterable[Pair]) -> list[list[str]]:
    """If A = B and B = C, then all three belong to one group (union-find)."""
    parent: dict[str, str] = {}

    def root(question: str) -> str:
        parent.setdefault(question, question)
        while parent[question] != question:
            question = parent[question]
        return question

    for pair in pairs:
        a, b = root(normalize(pair.a)), root(normalize(pair.b))
        if pair.same and a != b:
            parent[b] = a

    groups: dict[str, list[str]] = {}
    for question in parent:
        groups.setdefault(root(question), []).append(question)
    return list(groups.values())


def load_repeated(pair_count: int) -> list[list[str]]:
    """Traffic 1: random questions. Nearly all have one wording, so they repeat word by word,
    like a chat window with buttons for common questions."""
    _, unused = load_quora(5_000, 40_000)
    unused = unused[USED_PAIRS:]
    if len(unused) < pair_count:
        raise ValueError("Not enough unused pairs")
    # Pairs marked "different" stay in: they are the similar but not equal questions that
    # can lead to wrong answers.
    return group_by_meaning(unused[:pair_count])


def load_own_words(group_count: int) -> list[list[str]]:
    """Traffic 2: questions that people really asked in 5 to 20 ways, like free typing.

    Each one brings a similar question with another meaning, to give the cache a chance to
    be wrong. Larger groups are left out, because long chains of pairs collect label errors.
    """
    tune, other = load_quora(5_000, 40_000)
    used = {normalize(q) for p in tune + other[:USED_PAIRS] for q in (p.a, p.b)}
    pairs = [
        p
        for p in load_quora_large()
        if normalize(p.a) not in used and normalize(p.b) not in used
    ]
    groups = group_by_meaning(pairs)
    group_of = {q: i for i, group in enumerate(groups) for q in group}
    similar: dict[int, list[int]] = {}
    for pair in pairs:
        a, b = group_of[normalize(pair.a)], group_of[normalize(pair.b)]
        if not pair.same and a != b:
            similar.setdefault(a, []).append(b)
            similar.setdefault(b, []).append(a)

    rng = random.Random(SEED)
    large = [
        i for i, group in enumerate(groups) if 5 <= len(group) <= 20 and i in similar
    ]
    chosen = rng.sample(large, group_count)
    neighbours = [rng.choice(similar[i]) for i in chosen]
    return [groups[i] for i in dict.fromkeys(chosen + neighbours)]


def build_trace(groups: list[list[str]], size: int, exponent: float) -> list[Request]:
    """Zipf traffic: the question on rank r is asked in proportion to 1 / r ** exponent.

    A few questions are very popular and most are rare. The exponent says how extreme it is.
    """
    rng = random.Random(SEED)
    order = list(range(len(groups)))
    rng.shuffle(order)  # popularity must not depend on the order in the dataset
    weights = list(accumulate(1 / rank**exponent for rank in range(1, len(order) + 1)))
    intents = rng.choices(order, cum_weights=weights, k=size)
    return [Request(rng.choice(groups[intent]), intent) for intent in intents]


class Judge:
    """The mock repeats the question it answered, so we can see where an answer came from."""

    def __init__(self, groups: list[list[str]]) -> None:
        self.intent_of = {q: i for i, group in enumerate(groups) for q in group}

    def source(self, answer: str) -> str:
        return normalize(answer.removeprefix(MOCK_PREFIX))

    def is_right(self, request: Request, answer: str) -> bool:
        return self.intent_of[self.source(answer)] == request.intent


def describe(trace: list[Request]) -> dict:
    texts = Counter(request.question for request in trace)
    intents = Counter(request.intent for request in trace)
    return {
        "requests": len(trace),
        "different_texts": len(texts),
        "different_meanings": len(intents),
        "share_of_top_10_meanings": sum(n for _, n in intents.most_common(10))
        / len(trace),
        # No cache can do better, because every meaning must be answered once.
        "best_possible_hit_rate": 1 - len(intents) / len(trace),
    }
