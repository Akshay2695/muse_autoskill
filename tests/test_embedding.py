"""Unit tests for skills/embedding.py."""

from __future__ import annotations

import math
from unittest.mock import MagicMock

import pytest

from skills.embedding import cosine, embed_text, EMBEDDING_MODEL


# ---------------------------------------------------------------------------
# cosine()
# ---------------------------------------------------------------------------

def test_cosine_identical_vectors_returns_one():
    v = [1.0, 0.5, -0.3]
    assert math.isclose(cosine(v, v), 1.0, rel_tol=1e-9)


def test_cosine_orthogonal_vectors_returns_zero():
    a = [1.0, 0.0]
    b = [0.0, 1.0]
    assert math.isclose(cosine(a, b), 0.0, abs_tol=1e-9)


def test_cosine_opposite_vectors_returns_minus_one():
    a = [1.0, 0.0]
    b = [-1.0, 0.0]
    assert math.isclose(cosine(a, b), -1.0, rel_tol=1e-9)


def test_cosine_zero_vector_returns_zero():
    a = [0.0, 0.0, 0.0]
    b = [1.0, 2.0, 3.0]
    assert cosine(a, b) == 0.0
    assert cosine(b, a) == 0.0


def test_cosine_symmetric():
    a = [0.1, 0.9, -0.4]
    b = [0.8, 0.2, 0.5]
    assert math.isclose(cosine(a, b), cosine(b, a), rel_tol=1e-9)


def test_cosine_positive_correlation():
    a = [1.0, 2.0, 3.0]
    b = [2.0, 4.0, 6.0]  # same direction, 2x scale
    assert math.isclose(cosine(a, b), 1.0, rel_tol=1e-9)


# ---------------------------------------------------------------------------
# embed_text()
# ---------------------------------------------------------------------------

def test_embed_text_calls_client_and_returns_vector():
    mock_client = MagicMock()
    mock_client.embeddings.create.return_value.data = [
        MagicMock(embedding=[0.1, 0.2, 0.3])
    ]

    result = embed_text("hello world", mock_client)

    mock_client.embeddings.create.assert_called_once_with(
        input=["hello world"], model=EMBEDDING_MODEL
    )
    assert result == [0.1, 0.2, 0.3]


def test_embed_text_uses_custom_model():
    mock_client = MagicMock()
    mock_client.embeddings.create.return_value.data = [MagicMock(embedding=[1.0])]

    embed_text("text", mock_client, model="text-embedding-ada-002")

    _, kwargs = mock_client.embeddings.create.call_args
    assert kwargs["model"] == "text-embedding-ada-002"
