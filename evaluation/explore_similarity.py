"""See how the embedding model scores different kinds of question pairs.

A small hand-written sample to build intuition. The real evaluation is patch 5.
Run: uv run python -m evaluation.explore_similarity
"""

import asyncio

from app.config import get_settings
from app.embeddings.service import Embedder, cosine_similarity

PAIRS = {
    "SAME MEANING (should hit)": [
        ("How do I reset my password?", "I forgot my password, what now?"),
        ("How do I reset my password?", "how can i change my password"),
        ("What is Redis?", "Explain Redis to me"),
        ("How do I cancel my order?", "I want to call off my purchase"),
        ("What are your opening hours?", "When are you open?"),
    ],
    "LOOKS SIMILAR, DIFFERENT ANSWER (must not hit)": [
        ("How do I enable 2FA?", "How do I disable 2FA?"),
        (
            "What is the refund limit for 30 days?",
            "What is the refund limit for 60 days?",
        ),
        ("Is Python faster than Java?", "Is Java faster than Python?"),
        ("Can I take aspirin with food?", "Can I take aspirin without food?"),
        ("What is the capital of Austria?", "What is the capital of Australia?"),
    ],
    "UNRELATED (must not hit)": [
        ("How do I reset my password?", "What is the capital of France?"),
        ("What is Redis?", "How do I bake bread?"),
    ],
}


async def main() -> None:
    settings = get_settings()
    embedder = Embedder(settings.embedding_model, settings.embedding_cache_dir)
    for group, pairs in PAIRS.items():
        print(f"\n{group}")
        scored = []
        for first, second in pairs:
            a, b = await embedder.embed([first, second])
            scored.append((cosine_similarity(a, b), first, second))
        for score, first, second in sorted(scored, reverse=True):
            print(f"  {score:.3f}  {first}  |  {second}")


if __name__ == "__main__":
    asyncio.run(main())
