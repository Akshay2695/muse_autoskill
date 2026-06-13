"""Shared embedding utilities: cosine similarity + OpenAI text-embedding-3-small."""

from __future__ import annotations

import math

EMBEDDING_MODEL: str = "text-embedding-3-small"


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two equal-length float vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def embed_text(text: str, client, *, model: str = EMBEDDING_MODEL) -> list[float]:
    """Call the OpenAI embeddings API and return the flat embedding vector.

    Callers are responsible for handling exceptions and falling back to
    alternative similarity methods when the API is unavailable.
    """
    response = client.embeddings.create(input=[text], model=model)
    return response.data[0].embedding
