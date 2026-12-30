"""These tests use the real verifier model. The first run downloads it (about 90 MB)."""

from types import SimpleNamespace

import pytest

from app import main
from app.cache.verifier import Verifier
from app.config import get_settings
from evaluation.datasets import load_hard_pairs


@pytest.fixture(scope="module")
def verifier():
    settings = get_settings()
    return Verifier(settings.verifier_model, settings.embedding_cache_dir)


def test_every_wrong_hard_pair_is_rejected(verifier):
    """The mistakes that similarity alone could not avoid."""
    pairs = [(p.a, p.b) for p in load_hard_pairs() if not p.same]
    limit = get_settings().verifier_threshold
    accepted = [
        pair
        for pair, score in zip(pairs, verifier.score_pairs(pairs), strict=True)
        if score >= limit
    ]
    assert accepted == []


def test_paraphrases_can_pass(verifier):
    pairs = [
        ("How do I reset my password?", "how can i change my password"),
        ("What are your opening hours?", "When are you open?"),
    ]
    assert min(verifier.score_pairs(pairs)) > 0.8


def test_order_does_not_matter(verifier):
    a, b = "How do I contact support?", "I need to talk to customer service"
    [first], [second] = verifier.score_pairs([(a, b)]), verifier.score_pairs([(b, a)])
    assert first == pytest.approx(second, abs=1e-4)


def test_text_that_does_not_fit_is_not_trusted(verifier):
    long = "word " * 400
    short = ("What is Redis?", "What is Redis?")
    assert verifier.score_pairs([(long, long)]) == [0.0]
    scores = verifier.score_pairs(
        [short, (long, long)]
    )  # one long pair must not spoil others
    assert scores[0] > 0.8
    assert scores[1] == 0.0


@pytest.mark.parametrize(("has_verifier", "expected"), [(True, 0.93), (False, 0.975)])
def test_threshold_is_strict_without_the_verifier(has_verifier, expected):
    state = SimpleNamespace(
        embedder=SimpleNamespace(model_name="m"),
        verifier=object() if has_verifier else None,
    )
    request = SimpleNamespace(app=SimpleNamespace(state=state))
    assert main.get_semantic_cache(request, redis=None).threshold == expected
