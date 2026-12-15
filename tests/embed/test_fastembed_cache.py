import os
import stat
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from agentmem.config import ConfigError, Settings, load_settings
from agentmem.embed.base import EmbedderError
from agentmem.embed.factory import create_embedder
from agentmem.embed.fastembed_embedder import FastEmbedEmbedder

CALLS: list[dict] = []


class FakeTextEmbedding:
    fail = False

    def __init__(self, model_name, cache_dir=None):
        CALLS.append({"model_name": model_name, "cache_dir": cache_dir})
        if FakeTextEmbedding.fail:
            raise RuntimeError("not in cache")

    @staticmethod
    def list_supported_models():
        return [{"model": "BAAI/bge-small-en-v1.5", "dim": 384}]

    def embed(self, texts):
        for _ in texts:
            yield np.ones(384)


@pytest.fixture(autouse=True)
def fake_fastembed(monkeypatch):
    CALLS.clear()
    FakeTextEmbedding.fail = False
    module = types.ModuleType("fastembed")
    module.TextEmbedding = FakeTextEmbedding
    monkeypatch.setitem(sys.modules, "fastembed", module)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)


def test_cache_dir_is_passed_and_created_private(tmp_path):
    cache = tmp_path / "a" / "cache"

    FastEmbedEmbedder("BAAI/bge-small-en-v1.5", cache)

    assert CALLS[0]["cache_dir"] == str(cache)
    if os.name == "posix":
        assert stat.S_IMODE(cache.stat().st_mode) == 0o700


def test_factory_passes_the_configured_cache_dir(tmp_path):
    settings = Settings.model_validate({"embedding": {"cache_dir": str(tmp_path / "c")}})

    create_embedder(settings)

    assert CALLS[0]["cache_dir"] == str(tmp_path / "c")


def test_offline_without_cached_model_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    FakeTextEmbedding.fail = True

    with pytest.raises(EmbedderError, match="not cached.*HF_HUB_OFFLINE=1"):
        FastEmbedEmbedder("BAAI/bge-small-en-v1.5", tmp_path / "c")


def test_unreadable_cache_dir_is_an_embedder_error(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")

    with pytest.raises(EmbedderError, match="cache directory"):
        FastEmbedEmbedder("BAAI/bge-small-en-v1.5", blocker / "sub")


def test_default_cache_dir_is_under_the_user_cache():
    cache = Settings().embedding.cache_dir

    assert cache == Path.home() / ".cache" / "agentmem"


def test_cache_dir_expands_tilde():
    settings = Settings.model_validate({"embedding": {"cache_dir": "~/models"}})

    assert settings.embedding.cache_dir == Path.home() / "models"


@pytest.mark.parametrize("value", ["", "   "])
def test_empty_cache_dir_is_rejected(value):
    with pytest.raises(ValueError, match="cache_dir"):
        Settings.model_validate({"embedding": {"cache_dir": value}})


def test_empty_cache_dir_in_a_file_is_a_config_error(tmp_path):
    file = tmp_path / "agentmem.toml"
    file.write_text('[embedding]\ncache_dir = ""\n')

    with pytest.raises(ConfigError):
        load_settings(file)


def test_cache_dir_inside_a_source_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="inside the ingested source"):
        Settings.model_validate(
            {
                "sources": [{"path": str(tmp_path / "notes")}],
                "embedding": {"cache_dir": str(tmp_path / "notes" / ".cache")},
            }
        )


def test_config_hash_ignores_cache_dir(tmp_path):
    one = Settings.model_validate({"embedding": {"cache_dir": str(tmp_path / "x")}})
    two = Settings.model_validate({"embedding": {"cache_dir": str(tmp_path / "y")}})

    assert one.config_hash() == two.config_hash()


def test_importing_embed_needs_no_fastembed():
    code = (
        "import sys; sys.modules['fastembed'] = None;"
        "import agentmem.embed, agentmem.embed.factory, agentmem.embed.fastembed_embedder"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
