from pathlib import Path

import pytest

from agentmem import config as config_module
from agentmem.config import Settings, git_sha, manifest_dict
from agentmem.embed.hashing import HashingEmbedder
from agentmem.engine import MemoryEngine


def _settings(tmp_path: Path, **extra: object) -> Settings:
    return Settings.model_validate({"db_path": tmp_path / "m.duckdb", "seed": 7, **extra})


def _open(settings: Settings) -> MemoryEngine:
    return MemoryEngine.open(settings, embedder=HashingEmbedder(dim=32))


def test_open_inserts_exactly_one_run(tmp_path: Path) -> None:
    settings = _settings(tmp_path, models={"extraction": {"api_key": "sk-secret-123"}})
    with _open(settings) as engine:
        runs = engine._store.list_runs()
    assert len(runs) == 1
    run = runs[0]
    assert run.config_hash == settings.config_hash()
    assert run.seed == 7
    assert run.git_sha
    assert run.flags.disable_gardener is False
    assert run.model_ids["extraction"] == "qwen2.5-7b-instruct"
    assert run.model_ids["extraction_host"] == "localhost"
    assert "embedding" in run.model_ids


def test_hash_is_stable_and_flag_sensitive(tmp_path: Path) -> None:
    assert _settings(tmp_path).config_hash() == _settings(tmp_path).config_hash()
    flagged = _settings(tmp_path, ablation={"overwrite_only": True})
    assert flagged.config_hash() != _settings(tmp_path).config_hash()


def test_no_secret_in_stored_manifest(tmp_path: Path) -> None:
    settings = _settings(
        tmp_path,
        models={"extraction": {"api_key": "sk-secret-123", "api_key_env": "MY_KEY_ENV"}},
    )
    with _open(settings) as engine:
        stored = engine._store.list_runs()[0].model_dump_json()
    assert "sk-secret-123" not in stored
    assert "sk-secret-123" not in str(manifest_dict(settings))


def test_git_sha_unknown_outside_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    config_module._git_sha_in.cache_clear()
    assert git_sha() == "unknown"
    with _open(_settings(tmp_path)) as engine:
        assert engine._store.list_runs()[0].git_sha == "unknown"
    config_module._git_sha_in.cache_clear()


def test_git_sha_unknown_when_git_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("git")

    monkeypatch.setattr(config_module.subprocess, "run", boom)
    config_module._git_sha_in.cache_clear()
    assert git_sha() == "unknown"
    config_module._git_sha_in.cache_clear()


def test_manifest_dict_keys(tmp_path: Path) -> None:
    data = manifest_dict(_settings(tmp_path))
    assert set(data) == {"config_hash", "flags", "model_ids", "seed", "git_sha"}
    assert data["seed"] == 7
