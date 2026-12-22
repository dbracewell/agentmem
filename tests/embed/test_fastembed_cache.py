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
from agentmem.engine import MemoryEngine

CALLS: list[dict] = []


class FakeTextEmbedding:
    fail = False

    def __init__(self, model_name, cache_dir=None, local_files_only=False):
        CALLS.append(
            {"model_name": model_name, "cache_dir": cache_dir, "local_files_only": local_files_only}
        )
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

    assert CALLS[0]["local_files_only"] is True


def test_online_does_not_force_local_files(tmp_path):
    FastEmbedEmbedder("BAAI/bge-small-en-v1.5", tmp_path / "c")

    assert CALLS[0]["local_files_only"] is False


def test_symlinked_cache_dir_is_refused(tmp_path):
    target = tmp_path / "real"
    target.mkdir(mode=0o755)
    link = tmp_path / "link"
    link.symlink_to(target)

    with pytest.raises(EmbedderError, match="symbolic link"):
        FastEmbedEmbedder("BAAI/bge-small-en-v1.5", link)

    assert stat.S_IMODE(target.stat().st_mode) == 0o755


def test_default_and_empty_cache_dir_in_the_embedder(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))

    FastEmbedEmbedder("BAAI/bge-small-en-v1.5")

    assert CALLS[0]["cache_dir"] == str(tmp_path / ".cache" / "agentmem")
    with pytest.raises(EmbedderError, match="must not be empty"):
        FastEmbedEmbedder("BAAI/bge-small-en-v1.5", "")


def test_implicit_config_cannot_set_cache_dir(tmp_path, monkeypatch):
    (tmp_path / "agentmem.toml").write_text('[embedding]\ncache_dir = "~"\n')
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ConfigError, match="embedding.cache_dir"):
        load_settings()

    assert load_settings(tmp_path / "agentmem.toml").embedding.cache_dir == Path.home()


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


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions only")
def test_existing_permissive_cache_dir_is_tightened_to_owner_only(tmp_path):
    cache = tmp_path / "existing"
    cache.mkdir(mode=0o755)
    cache.chmod(0o755)

    FastEmbedEmbedder("BAAI/bge-small-en-v1.5", cache)

    assert stat.S_IMODE(cache.stat().st_mode) == 0o700


@pytest.mark.skipif(os.name != "posix", reason="POSIX ownership only")
def test_cache_dir_owned_by_another_user_is_refused(tmp_path, monkeypatch):
    cache = tmp_path / "other"
    cache.mkdir(mode=0o755)
    cache.chmod(0o755)
    other_uid = cache.stat().st_uid + 1
    monkeypatch.setattr(os, "geteuid", lambda: other_uid)

    with pytest.raises(EmbedderError, match="owned by another user"):
        FastEmbedEmbedder("BAAI/bge-small-en-v1.5", cache)

    assert stat.S_IMODE(cache.stat().st_mode) == 0o755


@pytest.mark.skipif(os.name != "posix", reason="POSIX ownership only")
def test_cache_dir_of_the_effective_user_is_accepted_when_real_uid_differs(tmp_path, monkeypatch):
    cache = tmp_path / "mine"
    cache.mkdir()
    other_uid = cache.stat().st_uid + 1
    monkeypatch.setattr(os, "getuid", lambda: other_uid)

    FastEmbedEmbedder("BAAI/bge-small-en-v1.5", cache)

    assert CALLS[0]["cache_dir"] == str(cache)


def test_unknown_user_in_cache_dir_is_an_embedder_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    with pytest.raises(EmbedderError, match="no_such_user_xyz"):
        FastEmbedEmbedder("BAAI/bge-small-en-v1.5", "~no_such_user_xyz/cache")

    assert CALLS == []
    assert list(tmp_path.iterdir()) == []


def test_missing_home_directory_is_an_embedder_error(monkeypatch):
    def no_home(cls):
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(Path, "home", classmethod(no_home))

    with pytest.raises(EmbedderError, match="home directory"):
        FastEmbedEmbedder("BAAI/bge-small-en-v1.5")

    assert CALLS == []


def test_offline_with_cached_model_succeeds_without_downloading(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    cache = tmp_path / "c"

    embedder = FastEmbedEmbedder("BAAI/bge-small-en-v1.5", cache)

    assert embedder.dim == 384
    assert CALLS[0]["cache_dir"] == str(cache)
    assert CALLS[0]["local_files_only"] is True


@pytest.mark.parametrize("value", ["0", "false", ""])
def test_falsy_hf_hub_offline_does_not_force_local_files(tmp_path, monkeypatch, value):
    monkeypatch.setenv("HF_HUB_OFFLINE", value)

    FastEmbedEmbedder("BAAI/bge-small-en-v1.5", tmp_path / "c")

    assert CALLS[0]["local_files_only"] is False


def test_cache_dir_via_env_expands_tilde_and_rejects_empty():
    settings = load_settings(env={"AGENTMEM_EMBEDDING__CACHE_DIR": "~/env-models"})
    assert settings.embedding.cache_dir == Path.home() / "env-models"

    with pytest.raises(ConfigError, match=r"embedding\.cache_dir"):
        load_settings(env={"AGENTMEM_EMBEDDING__CACHE_DIR": ""})


def test_implicit_config_cache_dir_may_be_overridden_by_env(tmp_path, monkeypatch):
    (tmp_path / "agentmem.toml").write_text('[embedding]\ncache_dir = "/untrusted"\n')
    monkeypatch.chdir(tmp_path)

    settings = load_settings(env={"AGENTMEM_EMBEDDING__CACHE_DIR": str(tmp_path / "mine")})

    assert settings.embedding.cache_dir == tmp_path / "mine"


def test_cache_dir_equal_to_source_is_rejected_but_shared_prefix_sibling_is_allowed(tmp_path):
    notes = tmp_path / "notes"
    with pytest.raises(ValueError, match="inside the ingested source"):
        Settings.model_validate(
            {
                "sources": [{"path": str(notes)}],
                "embedding": {"cache_dir": str(notes)},
            }
        )

    sibling = tmp_path / "notes-cache"
    settings = Settings.model_validate(
        {
            "sources": [{"path": str(notes)}],
            "embedding": {"cache_dir": str(sibling)},
        }
    )
    assert settings.embedding.cache_dir == sibling


def test_ingest_path_skips_configured_cache_dir(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "keep.md").write_text("hello world")
    cache = workspace / "model_cache"
    cache.mkdir()
    (cache / "README.md").write_text("model card that must not be ingested")

    settings = Settings.model_validate(
        {
            "db_path": str(tmp_path / "db.duckdb"),
            "embedding": {"provider": "hashing", "cache_dir": str(cache)},
        }
    )
    with MemoryEngine.open(settings) as engine:
        report = engine.ingest_path(workspace)

    assert report.files_ingested == 1
    assert report.errors == []
