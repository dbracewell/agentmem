import tomllib
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from agentmem.config import (
    ConfigError,
    RunManifest,
    Settings,
    TieringMode,
    load_settings,
)
from agentmem.models import SourceKind

EXAMPLE = Path(__file__).resolve().parents[1] / "agentmem.example.toml"


@pytest.fixture(autouse=True)
def empty_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def write(tmp_path, text):
    path = tmp_path / "agentmem.toml"
    path.write_text(text)
    return path


def test_defaults_match_the_architecture():
    settings = load_settings(env={})
    assert settings.db_path == Path(".agentmem/memory.duckdb")
    assert settings.sources == []
    assert settings.embedding.model == "BAAI/bge-small-en-v1.5"
    assert settings.models.synthesis.base_url == "http://localhost:8080/v1"
    assert settings.models.frontier is None
    assert settings.resolver.vector_threshold == 0.88
    assert settings.gardener.interval_seconds == 300
    assert settings.decay.enabled is False
    assert settings.ablation.tiering_mode is TieringMode.ALL_SMALL


def test_precedence_is_overrides_env_file_defaults(tmp_path):
    path = write(tmp_path, "[gardener]\ninterval_seconds = 1\nidle_seconds = 2\nbatch_size = 3\n")
    settings = load_settings(
        path,
        env={"AGENTMEM_GARDENER__IDLE_SECONDS": "20", "AGENTMEM_GARDENER__BATCH_SIZE": "30"},
        overrides={"gardener": {"batch_size": 300}},
    )
    assert settings.gardener.interval_seconds == 1
    assert settings.gardener.idle_seconds == 20
    assert settings.gardener.batch_size == 300
    assert settings.gardener.dedup_threshold == 0.9


def test_none_overrides_are_ignored(tmp_path):
    write(tmp_path, 'db_path = "file.duckdb"\n')
    overrides = {"db_path": None, "ablation": {"tiering_mode": None}}
    settings = load_settings(env={}, overrides=overrides)
    assert settings.db_path == Path("file.duckdb")


def test_nested_none_overrides_do_not_materialize_optional_section():
    overrides = {"models": {"frontier": {"model": None}}}
    settings = load_settings(env={}, overrides=overrides)
    assert settings.models.frontier is None


def test_nested_none_overrides_do_not_hide_invalid_file_section(tmp_path):
    path = write(tmp_path, 'ablation = "invalid"\n')
    with pytest.raises(ConfigError, match=r"(?m)^  ablation: "):
        load_settings(path, env={}, overrides={"ablation": {"tiering_mode": None}})


def test_precedence_for_lists_and_top_level_keys(tmp_path):
    path = write(tmp_path, 'seed = 1\n[[sources]]\npath = "/from-file"\n')
    from_env = load_settings(
        path,
        env={"AGENTMEM_SEED": "2", "AGENTMEM_SOURCES": '[{"path": "/from-env"}]'},
    )
    assert from_env.seed == 2
    assert [src.path for src in from_env.sources] == [Path("/from-env")]

    from_override = load_settings(
        path,
        env={"AGENTMEM_SEED": "2", "AGENTMEM_SOURCES": '[{"path": "/from-env"}]'},
        overrides={"seed": 3, "sources": [{"path": "/from-override"}]},
    )
    assert from_override.seed == 3
    assert [src.path for src in from_override.sources] == [Path("/from-override")]


def test_environment_is_read_by_default(monkeypatch):
    monkeypatch.setenv("AGENTMEM_ABLATION__DISABLE_GARDENER", "true")
    assert load_settings().ablation.disable_gardener is True


def test_environment_accepts_json_and_nested_keys():
    env = {
        "AGENTMEM_SOURCES": '[{"path": "~/docs", "kind": "pdf"}]',
        "AGENTMEM_MODELS__FRONTIER__MODEL": "big",
        "UNRELATED": "{",
    }
    settings = load_settings(env=env)
    assert settings.sources[0].path == Path.home() / "docs"
    assert settings.sources[0].kind is SourceKind.PDF
    assert settings.models.frontier.model == "big"


@pytest.mark.parametrize(
    ("toml", "key"),
    [
        ("colour = 1", "colour"),
        ("[resolver]\nlexical_treshold = 0.5", "resolver.lexical_treshold"),
        ("[resolver]\nlexical_threshold = 1.5", "resolver.lexical_threshold"),
        ("[gardener]\nbatch_size = 0", "gardener.batch_size"),
        ('[ablation]\ntiering_mode = "huge"', "ablation.tiering_mode"),
        ('[embedding]\nprovider = "openai"', "embedding.provider"),
        ("[decay]\nhalf_life_days = inf", "decay.half_life_days"),
        ('[[sources]]\npath = "x"\nkind = "observation"', "sources.0"),
        ("[ingest]\nchunk_max_chars = 10\nchunk_overlap_chars = 10", "ingest"),
    ],
)
def test_invalid_file_values_name_the_key(tmp_path, toml, key):
    with pytest.raises(ConfigError, match=rf"(?m)^  {key}: "):
        load_settings(write(tmp_path, toml), env={})


def test_unknown_env_and_override_keys_are_rejected():
    with pytest.raises(ConfigError, match="db_pth"):
        load_settings(env={"AGENTMEM_DB_PTH": "x"})
    with pytest.raises(ConfigError, match="decay.enable"):
        load_settings(env={}, overrides={"decay": {"enable": True}})


def test_invalid_env_and_override_values_name_the_key():
    with pytest.raises(ConfigError, match=r"(?m)^  gardener\.batch_size: "):
        load_settings(env={"AGENTMEM_GARDENER__BATCH_SIZE": "0"})
    with pytest.raises(ConfigError, match=r"(?m)^  decay\.archive_below: "):
        load_settings(env={}, overrides={"decay": {"archive_below": 1.5}})


def test_settings_rejects_unknown_keys_directly():
    with pytest.raises(ValidationError):
        Settings(colour=1)


@pytest.mark.parametrize(
    ("toml", "message"),
    [("db_path = ", "not valid TOML"), (None, "cannot read")],
)
def test_unreadable_files_raise_config_error(tmp_path, toml, message):
    path = tmp_path / "missing.toml" if toml is None else write(tmp_path, toml)
    with pytest.raises(ConfigError, match=message):
        load_settings(path, env={})


def test_invalid_env_json_is_reported():
    with pytest.raises(ConfigError, match="AGENTMEM_SOURCES is not valid JSON"):
        load_settings(env={"AGENTMEM_SOURCES": "[oops"})


def test_api_keys_stay_out_of_errors_reprs_and_hashes():
    env = {"AGENTMEM_MODELS__EXTRACTION__API_KEY": "sk-secret"}
    settings = load_settings(env=env)
    assert settings.models.extraction.api_key.get_secret_value() == "sk-secret"
    assert "sk-secret" not in repr(settings)
    assert settings.config_hash() == Settings().config_hash()
    with pytest.raises(ConfigError) as caught:
        load_settings(env={"AGENTMEM_MODELS__EXTRACTION__APIKEY": "sk-secret"})
    assert "sk-secret" not in str(caught.value)


def test_config_hash_changes_with_settings():
    other = load_settings(env={}, overrides={"ablation": {"overwrite_only": True}})
    assert other.config_hash() != Settings().config_hash()


def test_run_manifest_requires_aware_time():
    fields = {"run_id": "run_1", "config_hash": "h", "flags": Settings().ablation}
    assert RunManifest(started_at=datetime(2025, 1, 1, tzinfo=UTC), **fields)
    with pytest.raises(ValidationError):
        RunManifest(started_at=datetime(2025, 1, 1), **fields)


def test_example_file_is_valid_and_shows_the_defaults():
    with EXAMPLE.open("rb") as handle:
        data = tomllib.load(handle)
    settings = load_settings(EXAMPLE, env={})
    assert settings.sources[0].kind is SourceKind.MARKDOWN
    assert settings.model_copy(update={"sources": []}) == Settings()
    assert set(data) == set(Settings.model_fields)
