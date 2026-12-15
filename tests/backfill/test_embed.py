import numpy as np
import pytest

from agentmem.config import Settings
from agentmem.embed.base import Embedder, normalize_rows
from agentmem.embed.factory import create_embedder, embedding_identity
from agentmem.embed.hashing import HashingEmbedder


def test_normalize_rows_gives_unit_rows_and_keeps_zero_rows():
    result = normalize_rows(np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32))
    assert np.allclose(result[0], [0.6, 0.8])
    assert np.all(result[1] == 0)


def test_hashing_embedder_is_deterministic_unit_length_float32():
    embedder: Embedder = HashingEmbedder(64)
    first = embedder.embed(["Ada works at Acme", ""])
    again = embedder.embed(["Ada works at Acme", ""])
    assert first.shape == (2, 64)
    assert first.dtype == np.float32
    assert np.array_equal(first, again)
    assert np.allclose(np.linalg.norm(first, axis=1), 1.0)


def test_hashing_embedder_similarity_tracks_word_overlap():
    vectors = HashingEmbedder().embed(["red apple pie", "red apple tart", "quantum chromodynamics"])
    assert vectors[0] @ vectors[1] > vectors[0] @ vectors[2]


def test_hashing_embedder_rejects_non_positive_dim():
    with pytest.raises(ValueError, match="dim"):
        HashingEmbedder(0)


def test_factory_builds_hashing_embedder_from_settings():
    settings = Settings.model_validate({"embedding": {"provider": "hashing", "dim": 32}})
    embedder = create_embedder(settings)
    assert embedder.dim == 32
    assert embedding_identity(settings) == (embedder.model_id, 32)


def test_embedding_identity_for_fastembed_does_not_load_a_model():
    settings = Settings()
    model_id, dim = embedding_identity(settings)
    assert model_id == settings.embedding.model
    assert dim == settings.embedding.dim
