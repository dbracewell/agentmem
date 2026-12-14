import subprocess
import sys

import numpy as np
import pytest

from agentmem.embed.base import normalize_rows
from agentmem.embed.hashing import HashingEmbedder

TEXTS = ["Alice works at Acme Corp", "", "?!", "snake_case_name", "\ud800"]


def test_hashing_embedder_fixture_defaults(hashing_embedder):
    assert hashing_embedder.dim == 384
    assert hashing_embedder.model_id == "hashing-v1"


def test_vectors_are_normalized_and_have_dim(hashing_embedder):
    vectors = hashing_embedder.embed(TEXTS)

    assert vectors.shape == (len(TEXTS), hashing_embedder.dim)
    assert vectors.dtype == np.float32
    assert np.linalg.norm(vectors, axis=1) == pytest.approx(1.0)


def test_dim_is_configurable():
    embedder = HashingEmbedder(16)
    vectors = embedder.embed(("a b c",))
    assert vectors.shape == (1, 16)
    assert vectors.dtype == np.float32
    assert np.linalg.norm(vectors, axis=1) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        HashingEmbedder(0)
    with pytest.raises(ValueError):
        HashingEmbedder(-4)


def test_no_texts(hashing_embedder):
    vectors = hashing_embedder.embed([])
    assert vectors.shape == (0, hashing_embedder.dim)
    assert vectors.dtype == np.float32


def test_same_text_gives_same_vector_alone_or_in_a_batch(hashing_embedder):
    batch = hashing_embedder.embed(TEXTS)

    for row, text in zip(batch, TEXTS, strict=True):
        np.testing.assert_array_equal(row, hashing_embedder.embed([text])[0])


def test_deterministic_across_processes(hashing_embedder):
    code = (
        "from agentmem.embed.hashing import HashingEmbedder;"
        "print(HashingEmbedder().embed(['Alice works at Acme'])[0].tolist())"
    )
    expected = str(hashing_embedder.embed(["Alice works at Acme"])[0].tolist())

    for seed in ("1", "2"):
        output = subprocess.run(
            [sys.executable, "-c", code],
            env={"PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
        )
        assert output.stdout.strip() == expected


def test_shared_words_score_higher_than_unrelated_texts(hashing_embedder):
    base, related, unrelated = hashing_embedder.embed(
        [
            "Alice works at Acme Corp",
            "Alice left Acme last year",
            "The recipe needs two ripe bananas",
        ]
    )

    assert base @ related > base @ unrelated


def test_case_punctuation_and_underscores_do_not_matter(hashing_embedder):
    first, second = hashing_embedder.embed(["max_file_bytes", "Max file, BYTES!"])

    assert first @ second == pytest.approx(1.0)


def test_normalize_rows_keeps_zero_rows_and_dtype():
    vectors = np.array([[0.0, 0.0], [3.0, 4.0]], dtype=np.float32)

    normalized = normalize_rows(vectors)

    assert normalized.dtype == np.float32
    np.testing.assert_allclose(normalized, [[0.0, 0.0], [0.6, 0.8]])
