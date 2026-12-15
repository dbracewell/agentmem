import subprocess
import sys
import types

import numpy as np
import pytest

from agentmem.config import Settings
from agentmem.embed.base import EmbedderError
from agentmem.embed.factory import create_embedder, embedding_identity
from agentmem.embed.fastembed_embedder import FastEmbedEmbedder
from agentmem.embed.hashing import HashingEmbedder


class FakeTextEmbedding:
    """Stands in for ``fastembed.TextEmbedding``, so no model is downloaded."""

    def __init__(self, model_name, cache_dir=None, local_files_only=False):
        self.model_name = model_name
        self.cache_dir = cache_dir

    @staticmethod
    def list_supported_models():
        return [{"model": "BAAI/bge-small-en-v1.5", "dim": 384}]

    def embed(self, texts):
        for _ in texts:
            yield np.full(384, 2.0)


@pytest.fixture
def fake_fastembed(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))  # the default cache_dir must not touch the real one
    module = types.ModuleType("fastembed")
    module.TextEmbedding = FakeTextEmbedding
    monkeypatch.setitem(sys.modules, "fastembed", module)
    return module


@pytest.fixture
def no_fastembed(monkeypatch):
    monkeypatch.setitem(sys.modules, "fastembed", None)  # makes the import fail


def settings(**embedding) -> Settings:
    return Settings.model_validate({"embedding": embedding})


def test_selects_hashing_with_the_configured_dim(no_fastembed):
    embedder = create_embedder(settings(provider="hashing", model="ignored-model", dim=32))

    assert isinstance(embedder, HashingEmbedder)
    assert embedder.dim == 32
    assert embedder.model_id == "hashing-v1"


def test_embedding_identity_needs_no_model(no_fastembed):
    assert embedding_identity(settings(provider="hashing", model="ignored", dim=64)) == (
        "hashing-v1",
        64,
    )
    assert embedding_identity(settings(provider="fastembed", model="my/model", dim=512)) == (
        "my/model",
        512,
    )


def test_fastembed_is_imported_lazily():
    code = (
        "import sys;"
        "import agentmem.embed.base;"
        "import agentmem.embed.hashing;"
        "import agentmem.embed.fastembed_embedder;"
        "import agentmem.embed.factory;"
        "from agentmem.config import Settings;"
        "agentmem.embed.factory.create_embedder("
        "Settings.model_validate({'embedding': {'provider': 'hashing'}})"
        ");"
        "assert 'fastembed' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_selects_fastembed_by_default(fake_fastembed):
    embedder = create_embedder(Settings())

    assert isinstance(embedder, FastEmbedEmbedder)
    assert embedder.model_id == "BAAI/bge-small-en-v1.5"
    assert embedder.dim == 384
    vectors = embedder.embed(("a", "b"))
    assert vectors.shape == (2, 384)
    assert vectors.dtype == np.float32
    assert np.linalg.norm(vectors, axis=1) == pytest.approx(1.0)
    empty = embedder.embed([])
    assert empty.shape == (0, 384)
    assert empty.dtype == np.float32


def test_fastembed_model_lookup_is_case_insensitive(fake_fastembed):
    embedder = create_embedder(settings(provider="fastembed", model="baai/bge-small-en-v1.5"))

    assert isinstance(embedder, FastEmbedEmbedder)
    assert embedder.model_id == "baai/bge-small-en-v1.5"
    assert embedder.dim == 384


def test_missing_extra_is_named(no_fastembed):
    with pytest.raises(EmbedderError, match=r"'embed' extra.*--extra embed"):
        create_embedder(Settings())


def test_unsupported_model(fake_fastembed):
    with pytest.raises(EmbedderError, match="does not support.*'nope'"):
        create_embedder(settings(model="nope"))


def test_dim_must_match_the_model(fake_fastembed):
    with pytest.raises(EmbedderError, match="set embedding.dim = 384"):
        create_embedder(settings(dim=768))


def test_model_load_failure(fake_fastembed, monkeypatch):
    def fail(self, model_name, cache_dir=None, local_files_only=False):
        raise ValueError("no network")

    monkeypatch.setattr(FakeTextEmbedding, "__init__", fail)

    with pytest.raises(EmbedderError, match="cannot load.*no network"):
        create_embedder(Settings())


@pytest.mark.model
def test_real_fastembed_model():
    pytest.importorskip("fastembed")

    embedder = create_embedder(Settings())

    assert embedder.embed(["hello"]).shape == (1, embedder.dim)
