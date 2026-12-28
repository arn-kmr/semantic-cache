"""These tests use the real embedding model. The first run downloads it."""

import asyncio
import time

import numpy as np
import pytest

from app.config import get_settings
from app.embeddings.service import Embedder, TextTooLong, cosine_similarity
from app.main import app, get_embedder


@pytest.fixture(scope="module")
def embedder():
    settings = get_settings()
    return Embedder(settings.embedding_model, settings.embedding_cache_dir)


def score(embedder, first, second):
    a, b = asyncio.run(embedder.embed([first, second]))
    return cosine_similarity(a, b)


def test_cosine_similarity_on_simple_vectors():
    right = np.array([1, 0], dtype=np.float32)
    up = np.array([0, 1], dtype=np.float32)
    assert cosine_similarity(right, right * 5) == pytest.approx(
        1
    )  # length does not matter
    assert cosine_similarity(right, up) == pytest.approx(0)
    assert cosine_similarity(right, -right) == pytest.approx(-1)


def test_vectors_have_the_expected_shape(embedder):
    [vector] = asyncio.run(embedder.embed(["What is Redis?"]))
    assert vector.shape == (384,)
    assert vector.dtype == np.float32
    assert np.linalg.norm(vector) == pytest.approx(1, abs=1e-4)


def test_paraphrase_scores_higher_than_unrelated(embedder):
    question = "How do I reset my password?"
    assert score(embedder, question, "I forgot my password, what now?") > 0.8
    assert score(embedder, question, "What is the capital of France?") < 0.6


def test_known_weakness_opposites_can_beat_a_paraphrase(embedder):
    """Not a feature. It records why similarity alone is unsafe (see patch 6)."""
    paraphrase = score(
        embedder, "How do I reset my password?", "I forgot my password, what now?"
    )
    opposite = score(embedder, "How do I enable 2FA?", "How do I disable 2FA?")
    assert opposite > paraphrase


def test_text_beyond_the_model_limit_is_refused(embedder):
    with pytest.raises(TextTooLong):
        asyncio.run(embedder.embed(["word " * 600]))


def test_embedding_runs_outside_the_event_loop(embedder, monkeypatch):
    monkeypatch.setattr(embedder, "_embed", lambda texts: time.sleep(0.3))

    async def run():
        work = asyncio.create_task(embedder.embed(["x"]))
        ticks = 0
        while not work.done():
            await asyncio.sleep(0.01)
            ticks += 1
        return ticks

    assert asyncio.run(run()) > 3  # other work continued while the embedding ran


def test_similarity_route(client, embedder):
    app.dependency_overrides[get_embedder] = lambda: embedder

    same = client.post(
        "/v1/similarity", json={"first": "What is Redis?", "second": "What is Redis?"}
    )
    too_long = client.post(
        "/v1/similarity", json={"first": "word " * 600, "second": "hi"}
    )

    assert same.json()["similarity"] == pytest.approx(1, abs=1e-3)
    assert too_long.status_code == 422


def test_without_the_model_only_similarity_is_unavailable(client):
    assert (
        client.post("/v1/similarity", json={"first": "a", "second": "b"}).status_code
        == 503
    )
    assert client.post("/v1/chat", json={"prompt": "What is Redis?"}).status_code == 200
