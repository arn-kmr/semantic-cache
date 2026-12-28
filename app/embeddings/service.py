"""Turn text into vectors, so that meaning can be compared with maths."""

import asyncio

import numpy as np
from fastembed import TextEmbedding
from numpy.typing import NDArray

Vector = NDArray[np.float32]


class TextTooLong(Exception):
    """The model would silently ignore the end of this text."""


def cosine_similarity(a: Vector, b: Vector) -> float:
    """Compare the direction of two vectors. 1 = same direction, 0 = unrelated."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


class Embedder:
    """Runs a small embedding model on this computer. No API calls, no cost per use."""

    def __init__(self, model_name: str, cache_dir: str) -> None:
        # The first run downloads the model (about 65 MB). Later runs read it from disk.
        self.model_name = model_name
        self.model = TextEmbedding(model_name, cache_dir=cache_dir)

    async def embed(self, texts: list[str]) -> list[Vector]:
        # This is heavy CPU work. Run directly, it would freeze every other request,
        # so we hand it to a separate thread.
        return await asyncio.to_thread(self._embed, texts)

    def _embed(self, texts: list[str]) -> list[Vector]:
        for text in texts:
            self._check_length(text)
        return [
            np.asarray(vector, dtype=np.float32) for vector in self.model.embed(texts)
        ]

    def _check_length(self, text: str) -> None:
        # The model reads at most 512 tokens. Two long texts with the same beginning and
        # different endings would get the same vector, so we refuse them.
        if self.model.model.tokenizer.encode(text).overflowing:
            raise TextTooLong("The text is too long for the embedding model")
