import re
import tomllib
import traceback
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from agentmem.config import (
    ConfigError,
    ModelSettings,
    ModelsSettings,
    RunManifest,
    Settings,
    SourceConfig,
    TieringMode,
    load_settings,
)
from agentmem.models import SourceKind

EXAMPLE = Path(__file__).resolve().parents[1] / "agentmem.example.toml"
USAGE_DOC = Path(__file__).resolve().parents[1] / "docs" / "usage.md"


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
    assert settings.resolver.type_aliases == {}
    assert settings.gardener.interval_seconds == 300
    assert settings.decay.enabled is False
    assert settings.ablation.tiering_mode is TieringMode.ALL_SMALL
    assert settings.ablation.source_fallback == "auto"
    assert settings.query.fallback_min_claim_score == 0.6
    assert settings.query.fallback_max_passages == 5


@pytest.mark.parametrize(
    "overrides",
    [
        {"ablation": {"source_fallback": "sometimes"}},
        {"query": {"fallback_min_claim_score": 1.1}},
        {"query": {"fallback_min_claim_score": -0.1}},
        {"query": {"fallback_max_passages": 0}},
        {"query": {"fallback_max_passages": 21}},
        {"query": {"unknown": 1}},
    ],
)
def test_source_fallback_settings_are_validated(overrides):
    with pytest.raises(ConfigError):
        load_settings(env={}, overrides=overrides)


def test_source_fallback_settings_load_from_file_and_env(tmp_path):
    path = write(
        tmp_path, '[ablation]\nsource_fallback = "off"\n[query]\nfallback_max_passages = 3\n'
    )
    settings = load_settings(path, env={"AGENTMEM_QUERY__FALLBACK_MIN_CLAIM_SCORE": "0.4"})
    assert settings.ablation.source_fallback == "off"
    assert settings.query.fallback_max_passages == 3
    assert settings.query.fallback_min_claim_score == 0.4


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


DOCUMENTED_EXTRA_BODY = {"chat_template_kwargs": {"enable_thinking": False}}


def test_documented_reasoning_setup_loads_and_is_inherited(tmp_path):
    text = EXAMPLE.read_text(encoding="utf-8")
    assert "AGENTMEM_MODELS__EXTRACTION__EXTRA_BODY" in text
    assert "enable_thinking = false" in text
    uncommented = text.replace("# extra_body = {", "extra_body = {").replace(
        "\ntimeout_seconds = 60\n", "\ntimeout_seconds = 180\n"
    )
    path = tmp_path / "agentmem.toml"
    path.write_text(uncommented, encoding="utf-8")
    settings = load_settings(path, env={})
    for table in (settings.models.extraction, settings.models.judge, settings.models.synthesis):
        assert table.extra_body == DOCUMENTED_EXTRA_BODY
        assert table.timeout_seconds == 180


def test_documented_env_form_gives_the_documented_extra_body():
    env = {
        "AGENTMEM_MODELS__EXTRACTION__EXTRA_BODY": (
            '{"chat_template_kwargs": {"enable_thinking": false}}'
        )
    }
    settings = load_settings(env=env)
    assert settings.models.extraction.extra_body == DOCUMENTED_EXTRA_BODY


def test_usage_doc_reasoning_section_and_snippets_match_loader(tmp_path):
    doc = USAGE_DOC.read_text(encoding="utf-8")
    heading = "## Reasoning models and a single local server"
    assert heading in doc
    section = doc.split(heading, 1)[1].split("\n## ", 1)[0]

    for phrase in (
        "[models.extraction]",
        "inherit",
        "ADR-0010",
        "Qwen3",
        "llama-server",
        "enable_thinking = false",
        "timeout_seconds",
        "default 60",
        "max_tokens",
        "AGENTMEM_MODELS__EXTRACTION__EXTRA_BODY",
    ):
        assert phrase in section

    toml_match = re.search(r"```toml\n(.*?)\n```", section, re.DOTALL)
    assert toml_match is not None
    cfg = tmp_path / "usage.toml"
    cfg.write_text(toml_match.group(1), encoding="utf-8")
    settings = load_settings(cfg, env={})
    for table in (
        settings.models.extraction,
        settings.models.gardener,
        settings.models.synthesis,
        settings.models.judge,
    ):
        assert table.extra_body == DOCUMENTED_EXTRA_BODY
        assert table.timeout_seconds == 180
        assert table.max_tokens == 4096

    env_match = re.search(r"export (AGENTMEM_MODELS__EXTRACTION__EXTRA_BODY)='([^']+)'", section)
    assert env_match is not None
    env_settings = load_settings(env={env_match.group(1): env_match.group(2)})
    assert env_settings.models.extraction.extra_body == DOCUMENTED_EXTRA_BODY


def test_example_reasoning_overrides_propagate_to_all_default_models(tmp_path):
    text = EXAMPLE.read_text(encoding="utf-8")
    uncommented = (
        text.replace("# extra_body = {", "extra_body = {")
        .replace("\ntimeout_seconds = 60\n", "\ntimeout_seconds = 180\n")
        .replace("\nmax_tokens = 1024\n", "\nmax_tokens = 4096\n")
    )
    # Not ./agentmem.toml: an implicit file may not set extra_body.
    path = tmp_path / "named.toml"
    path.write_text(uncommented, encoding="utf-8")
    settings = load_settings(path, env={})
    for table in (
        settings.models.extraction,
        settings.models.gardener,
        settings.models.synthesis,
        settings.models.judge,
    ):
        assert table.extra_body == DOCUMENTED_EXTRA_BODY
        assert table.timeout_seconds == 180
        assert table.max_tokens == 4096

    env_match = re.search(r"# (AGENTMEM_MODELS__EXTRACTION__EXTRA_BODY)='([^']+)'", text)
    assert env_match is not None
    env_settings = load_settings(env={env_match.group(1): env_match.group(2)})
    assert env_settings.models.extraction.extra_body == DOCUMENTED_EXTRA_BODY


def test_example_file_is_valid_and_shows_the_defaults():
    with EXAMPLE.open("rb") as handle:
        data = tomllib.load(handle)
    settings = load_settings(EXAMPLE, env={})
    assert settings.sources[0].path == Path.home() / "notes"
    assert settings.sources[0].kind is SourceKind.MARKDOWN
    assert settings.model_copy(update={"sources": []}) == Settings()
    assert set(data) == set(Settings.model_fields)


def test_deep_nested_precedence_preserves_sibling_keys(tmp_path):
    path = write(
        tmp_path,
        '[models.extraction]\nmodel = "from-file"\ntimeout_seconds = 15\nmax_tokens = 256\n',
    )
    settings = load_settings(
        path,
        env={
            "AGENTMEM_MODELS__EXTRACTION__TIMEOUT_SECONDS": "30",
            "AGENTMEM_MODELS__EXTRACTION__MAX_TOKENS": "512",
        },
        overrides={"models": {"extraction": {"max_tokens": 2048}}},
    )
    assert settings.models.extraction.model == "from-file"
    assert settings.models.extraction.timeout_seconds == 30.0
    assert settings.models.extraction.max_tokens == 2048
    assert settings.models.extraction.base_url == "http://localhost:8080/v1"


def test_falsy_overrides_and_empty_list_replace_lower_layers(tmp_path):
    path = write(
        tmp_path,
        "seed = 7\n"
        '[[sources]]\npath = "/from-file"\n'
        "[ablation]\ndisable_gardener = true\n"
        "[gardener]\nidle_seconds = 10\n",
    )
    settings = load_settings(
        path,
        env={"AGENTMEM_DECAY__ENABLED": "true"},
        overrides={
            "seed": 0,
            "sources": [],
            "ablation": {"disable_gardener": False},
            "gardener": {"idle_seconds": 0},
            "decay": {"enabled": False},
        },
    )
    assert settings.seed == 0
    assert settings.sources == []
    assert settings.ablation.disable_gardener is False
    assert settings.gardener.idle_seconds == 0.0
    assert settings.decay.enabled is False


def test_env_whole_table_json_merges_with_nested_key():
    env = {
        "AGENTMEM_MODELS__EXTRACTION": '{"model": "from-json", "max_tokens": 512}',
        "AGENTMEM_MODELS__EXTRACTION__MAX_TOKENS": "256",
    }
    settings = load_settings(env=env)
    assert settings.models.extraction.model == "from-json"
    assert settings.models.extraction.max_tokens == 256


def test_default_config_file_in_cwd_participates_in_precedence_and_validation(tmp_path):
    write(tmp_path, "seed = 10\n[decay]\nhalf_life_days = 45\n")
    settings = load_settings(env={"AGENTMEM_SEED": "20"}, overrides={"decay": {"enabled": True}})
    assert settings.seed == 20
    assert settings.decay.half_life_days == 45.0
    assert settings.decay.enabled is True

    write(tmp_path, "seed = ")
    with pytest.raises(ConfigError, match="not valid TOML"):
        load_settings(env={})


def test_frontier_api_key_excluded_from_hash_and_repr():
    without_key = load_settings(env={}, overrides={"models": {"frontier": {"model": "big"}}})
    with_key = load_settings(
        env={},
        overrides={"models": {"frontier": {"model": "big", "api_key": "sk-frontier"}}},
    )
    assert with_key.config_hash() == without_key.config_hash()
    assert "sk-frontier" not in repr(with_key)


@pytest.mark.parametrize(
    ("overrides", "key"),
    [
        ({"resolver": {"lexical_threshold": float("nan")}}, "resolver.lexical_threshold"),
        ({"ingest": {"debounce_seconds": float("nan")}}, "ingest.debounce_seconds"),
        ({"models": {"extraction": {"temperature": -0.1}}}, "models.extraction.temperature"),
        ({"models": {"extraction": {"model": ""}}}, "models.extraction.model"),
        ({"embedding": {"dim": 0}}, "embedding.dim"),
        ({"max_observation_chars": 0}, "max_observation_chars"),
    ],
)
def test_invalid_boundary_and_nan_values_are_rejected(overrides, key):
    with pytest.raises(ConfigError, match=rf"(?m)^  {key}: "):
        load_settings(env={}, overrides=overrides)


def test_run_manifest_rejects_naive_iso_string_and_converts_to_utc():
    fields = {"run_id": "run_1", "config_hash": "h", "flags": Settings().ablation}
    with pytest.raises(ValidationError):
        RunManifest(started_at="2025-01-01T00:00:00", **fields)
    manifest = RunManifest(started_at="2025-01-01T02:00:00+02:00", **fields)
    assert manifest.started_at == datetime(2025, 1, 1, tzinfo=UTC)


SECRET = "hunter2secret"  # noqa: S105 - fake credential to check it is never echoed


@pytest.mark.parametrize(
    "url",
    [
        "ftp://host/v1",
        "file:///etc/passwd",
        "localhost:8080/v1",
        "http:///v1",
        "http://",
        "http://host:port/v1",
        "http://host:99999/v1",
        "http://host:-1/v1",
        "http://ho st/v1",
        "ws://localhost:8080/v1",
        f"http://user:{SECRET}@host/v1",
        f"http://:{SECRET}@host/v1",
        f"https://{SECRET}@host/v1",
        f"http://user:{SECRET}@",
        f"http://evil.example\\@localhost:{SECRET}/v1",
        f"ftp://user:{SECRET}@host",
    ],
)
def test_bad_base_url_is_rejected_without_echoing_it(url):
    overrides = {"models": {"extraction": {"base_url": url}}}
    with pytest.raises(ConfigError, match=r"(?m)^  models\.extraction\.base_url: ") as caught:
        load_settings(env={}, overrides=overrides)
    assert SECRET not in "".join(traceback.format_exception(caught.value))
    with pytest.raises(ValidationError) as direct:
        ModelSettings(base_url=url)
    assert SECRET not in str(direct.value)


@pytest.mark.parametrize("name", ["", "1KEY", "MY-KEY", "MY KEY", "KEY\n", f"sk-{SECRET}"])
def test_invalid_api_key_env_is_rejected(name):
    overrides = {"models": {"extraction": {"api_key_env": name}}}
    with pytest.raises(ConfigError, match=r"models\.extraction\.api_key_env: ") as caught:
        load_settings(env={}, overrides=overrides)
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("table", ["", 'base_url = "http://localhost:8081/v1"'])
def test_frontier_table_must_name_its_model(tmp_path, table):
    path = write(tmp_path, f"[models.frontier]\n{table}\n")
    with pytest.raises(ConfigError, match=r"(?m)^  models\.frontier: .*'model' is required"):
        load_settings(path, env={})


@pytest.mark.parametrize(
    "toml", ['db_path = "~no-such-user-x/db"', '[[sources]]\npath = "~no-such-user-x/notes"']
)
def test_unknown_user_in_a_configured_path(tmp_path, toml):
    with pytest.raises(ConfigError, match="no such user"):
        load_settings(write(tmp_path, toml), env={})


def test_unknown_user_in_the_config_file_path():
    with pytest.raises(ConfigError, match="no such user"):
        load_settings("~no-such-user-x/agentmem.toml", env={})


REMOTE = '[models.extraction]\nbase_url = "https://models.example.test/v1"\n'


@pytest.mark.parametrize(
    ("toml", "env"),
    [
        ('[models.extraction]\napi_key_env = "HOME"\n', {}),
        ('[models.judge]\napi_key_env = "HOME"\n', {}),
        ('[models.frontier]\nmodel = "m"\napi_key_env = "HOME"\n', {}),
        (REMOTE + 'api_key = "k"\n', {}),
        (REMOTE, {"AGENTMEM_MODELS__EXTRACTION__API_KEY": "k"}),
        (REMOTE, {"AGENTMEM_MODELS__EXTRACTION__API_KEY_ENV": "K"}),
        (REMOTE.replace("models.example", "localhost.example") + 'api_key = "k"\n', {}),
        # A remote endpoint without a key would still receive the document chunks.
        (REMOTE, {}),
        (REMOTE + 'api_key = ""\n', {}),
        (REMOTE, {"AGENTMEM_MODELS__GARDENER__API_KEY": "k"}),
    ],
)
def test_implicit_file_may_not_send_secrets(tmp_path, toml, env):
    path = write(tmp_path, toml)
    with pytest.raises(ConfigError, match="pass --config"):
        load_settings(env=env)
    assert load_settings(path, env=env)
    assert load_settings("agentmem.toml", env=env)


@pytest.mark.parametrize(
    ("toml", "env"),
    [
        ('[models.extraction]\nbase_url = "http://127.0.0.2:1/v1"\napi_key = "k"\n', {}),
        ('[models.extraction]\nbase_url = "http://[::1]:1/v1"\napi_key = "k"\n', {}),
        ('[models.extraction]\nbase_url = "http://LOCALHOST/v1"\napi_key = "k"\n', {}),
        # The user's own base_url replaces the file's.
        (
            REMOTE,
            {
                "AGENTMEM_MODELS__EXTRACTION__BASE_URL": "https://mine.example.test/v1",
                "AGENTMEM_MODELS__EXTRACTION__API_KEY": "k",
            },
        ),
    ],
)
def test_implicit_file_that_sends_no_secret_loads(tmp_path, toml, env):
    write(tmp_path, toml)
    assert load_settings(env=env)


def test_user_environment_may_name_a_key_for_a_remote_endpoint():
    env = {
        "AGENTMEM_MODELS__EXTRACTION__BASE_URL": "https://mine.example.test/v1",
        "AGENTMEM_MODELS__EXTRACTION__API_KEY_ENV": "K",
    }
    assert load_settings(env=env).models.extraction.api_key_env == "K"


def test_bad_base_url_from_file_and_env_does_not_echo_credentials(tmp_path):
    url = f"http://user:{SECRET}@host/v1"
    path = write(tmp_path, f'[models.extraction]\nbase_url = "{url}"\n')
    with pytest.raises(ConfigError, match=r"models\.extraction\.base_url: ") as from_file:
        load_settings(path, env={})
    assert SECRET not in "".join(traceback.format_exception(from_file.value))

    with pytest.raises(ConfigError, match=r"models\.extraction\.base_url: ") as from_env:
        load_settings(env={"AGENTMEM_MODELS__EXTRACTION__BASE_URL": url})
    assert SECRET not in "".join(traceback.format_exception(from_env.value))


@pytest.mark.parametrize("name", ["A", "_", "_KEY_1", "OPENAI_API_KEY"])
def test_valid_api_key_env_names_are_accepted(name):
    assert ModelSettings(api_key_env=name).api_key_env == name


@pytest.mark.parametrize("name", ["$KEY", "KÉY", " KEY", f"sk-{SECRET}"])
def test_invalid_api_key_env_direct_validation_hides_input(name):
    with pytest.raises(ValidationError) as caught:
        ModelSettings(api_key_env=name)
    assert SECRET not in str(caught.value)


def test_frontier_without_model_is_rejected_via_env_overrides_and_direct():
    with pytest.raises(ConfigError, match=r"models\.frontier: .*'model' is required"):
        load_settings(env={"AGENTMEM_MODELS__FRONTIER__BASE_URL": "http://localhost:8081/v1"})
    with pytest.raises(ConfigError, match=r"models\.frontier: .*'model' is required"):
        load_settings(env={"AGENTMEM_MODELS__FRONTIER": "{}"})
    with pytest.raises(ConfigError, match=r"models\.frontier: .*'model' is required"):
        load_settings(env={}, overrides={"models": {"frontier": {}}})
    with pytest.raises(ValidationError, match="'model' is required"):
        ModelsSettings(frontier=ModelSettings())
    explicit_default = load_settings(
        env={}, overrides={"models": {"frontier": {"model": "qwen2.5-7b-instruct"}}}
    )
    assert explicit_default.models.frontier is not None
    assert explicit_default.models.frontier.model == "qwen2.5-7b-instruct"


def test_unknown_user_raises_validation_or_config_error_via_direct_and_env():
    with pytest.raises(ValidationError, match="no such user"):
        Settings(db_path="~no-such-user-x/db")
    with pytest.raises(ValidationError, match="no such user"):
        SourceConfig(path="~no-such-user-x/notes")
    with pytest.raises(ConfigError, match="no such user"):
        load_settings(env={"AGENTMEM_DB_PATH": "~no-such-user-x/db"})


def test_implicit_file_rejects_non_loopback_with_override_key_and_unspecified_ip(tmp_path):
    path = write(tmp_path, REMOTE)
    overrides = {"models": {"extraction": {"api_key": "k"}}}
    with pytest.raises(ConfigError, match="pass --config"):
        load_settings(env={}, overrides=overrides)
    assert load_settings(path, env={}, overrides=overrides)

    unspecified = write(
        tmp_path, '[models.extraction]\nbase_url = "http://0.0.0.0:8080/v1"\napi_key = "k"\n'
    )
    with pytest.raises(ConfigError, match="pass --config"):
        load_settings(env={})
    assert load_settings(unspecified, env={})


def test_implicit_file_with_benign_frontier_nulled_by_env_loads(tmp_path):
    env = {"AGENTMEM_MODELS": '{"frontier": null}'}
    write(tmp_path, '[models.frontier]\nmodel = "m"\nbase_url = "http://localhost:8081/v1"\n')
    assert load_settings(env=env).models.frontier is None


def test_implicit_file_with_frontier_api_key_env_nulled_by_env_is_rejected(tmp_path):
    env = {"AGENTMEM_MODELS": '{"frontier": null}'}
    path = write(tmp_path, '[models.frontier]\nmodel = "m"\napi_key_env = "HOME"\n')
    with pytest.raises(ConfigError, match="pass --config"):
        load_settings(env=env)
    assert load_settings(path, env=env).models.frontier is None


@pytest.mark.parametrize(
    ("toml", "env"),
    [
        ('models = "bad"\n', {"AGENTMEM_MODELS": "{}"}),
        ("[models]\nextraction = 1\n", {"AGENTMEM_MODELS__EXTRACTION": '{"model": "m"}'}),
    ],
)
def test_implicit_file_with_non_mapping_models_overridden_by_env(tmp_path, toml, env):
    write(tmp_path, toml)
    assert load_settings(env=env)


def test_example_file_loads_implicitly_and_documents_trust_rules(tmp_path):
    text = EXAMPLE.read_text(encoding="utf-8")
    write(tmp_path, text)
    assert load_settings(env={}).sources[0].path == Path.home() / "notes"
    assert "--config" in text
    assert "api_key_env" in text
    assert "non-loopback" in text
    assert "without credentials" in text
    assert "must name its `model`" in text


@pytest.mark.parametrize(
    "url",
    [
        "http://host:0/v1",
        "http://host:65536/v1",
        "http://host/v1\n",
        "http://host/v1\x00",
        f"http://{SECRET}:@host/v1",
    ],
)
def test_base_url_rejects_port_boundaries_control_chars_and_empty_password(url):
    with pytest.raises(ConfigError, match=r"(?m)^  models\.extraction\.base_url: ") as caught:
        load_settings(env={}, overrides={"models": {"extraction": {"base_url": url}}})
    assert SECRET not in "".join(traceback.format_exception(caught.value))


@pytest.mark.parametrize(
    "url",
    [
        "http://host:1/v1",
        "https://host:65535/v1",
        "HTTP://LOCALHOST:8080/v1",
    ],
)
def test_base_url_accepts_valid_port_boundaries_and_uppercase_scheme(url):
    assert ModelSettings(base_url=url).base_url == url


def test_base_url_assignment_rejects_credentials_without_echoing():
    model = ModelSettings()
    with pytest.raises(ValidationError) as caught:
        model.base_url = f"http://user:{SECRET}@host/v1"
    assert SECRET not in str(caught.value)


def test_frontier_table_accepts_model_supplied_by_env_and_rejects_empty_model(tmp_path):
    path = write(tmp_path, '[models.frontier]\nbase_url = "http://localhost:8081/v1"\n')
    settings = load_settings(path, env={"AGENTMEM_MODELS__FRONTIER__MODEL": "big"})
    assert settings.models.frontier is not None
    assert settings.models.frontier.model == "big"

    with pytest.raises(ConfigError, match=r"models\.frontier\.model: "):
        load_settings(path, env={"AGENTMEM_MODELS__FRONTIER__MODEL": ""})


def test_implicit_file_rejects_frontier_remote_key_ipv6_unspecified_and_env_json_key(tmp_path):
    frontier_remote = write(
        tmp_path,
        '[models.frontier]\nmodel = "big"\nbase_url = "https://models.example.test/v1"\n'
        'api_key = "k"\n',
    )
    with pytest.raises(ConfigError, match="pass --config"):
        load_settings(env={})
    assert load_settings(frontier_remote, env={}).models.frontier is not None

    ipv6_unspecified = write(
        tmp_path, '[models.extraction]\nbase_url = "http://[::]:8080/v1"\napi_key = "k"\n'
    )
    with pytest.raises(ConfigError, match="pass --config"):
        load_settings(env={})
    assert load_settings(ipv6_unspecified, env={})

    remote = write(tmp_path, REMOTE)
    env_json_key = {"AGENTMEM_MODELS": '{"extraction": {"api_key": "k"}}'}
    with pytest.raises(ConfigError, match="pass --config"):
        load_settings(env=env_json_key)
    assert load_settings(remote, env=env_json_key)

    env_json_replaced = {
        "AGENTMEM_MODELS": (
            '{"extraction": {"base_url": "https://mine.example.test/v1", "api_key": "k"}}'
        )
    }
    assert load_settings(env=env_json_replaced)


def test_config_path_tracks_loaded_file_and_is_excluded_from_serialization(tmp_path):
    assert Settings().config_path is None
    assert load_settings(env={}).config_path is None

    default_cfg = write(tmp_path, 'db_path = ".agentmem/memory.duckdb"\n')
    implicit = load_settings(env={})
    assert implicit.config_path == default_cfg.resolve()
    assert implicit == Settings()
    assert implicit.config_hash() == Settings().config_hash()
    assert "config_path" not in implicit.model_dump()
    assert "config_path" not in implicit.model_dump_json()

    custom = tmp_path / "custom.toml"
    custom.write_text('db_path = ".agentmem/memory.duckdb"\n')
    explicit = load_settings(custom, env={})
    assert explicit.config_path == custom.resolve()
    assert explicit == Settings()
    assert explicit.model_copy().config_path == custom.resolve()
    assert "config_path" not in explicit.model_dump()


def test_source_inside_or_equal_to_cache_dir_is_rejected(tmp_path):
    cache = tmp_path / "cache"
    nested = cache / "src"
    sibling = tmp_path / "cache-notes"
    nested.mkdir(parents=True)
    sibling.mkdir()
    link = tmp_path / "link_to_cache_src"
    link.symlink_to(nested)

    inside_cfg = tmp_path / "inside.toml"
    inside_cfg.write_text(
        f'[embedding]\ncache_dir = "{cache.as_posix()}"\n'
        f'[[sources]]\npath = "{nested.as_posix()}"\n'
    )
    with pytest.raises(ConfigError, match="inside embedding.cache_dir"):
        load_settings(inside_cfg, env={})

    equal_cfg = tmp_path / "equal.toml"
    equal_cfg.write_text(
        f'[embedding]\ncache_dir = "{cache.as_posix()}"\n[[sources]]\npath = "{cache.as_posix()}"\n'
    )
    with pytest.raises(ConfigError, match="embedding.cache_dir"):
        load_settings(equal_cfg, env={})

    link_cfg = tmp_path / "link.toml"
    link_cfg.write_text(
        f'[embedding]\ncache_dir = "{cache.as_posix()}"\n[[sources]]\npath = "{link.as_posix()}"\n'
    )
    with pytest.raises(ConfigError, match="inside embedding.cache_dir"):
        load_settings(link_cfg, env={})

    sibling_cfg = tmp_path / "sibling.toml"
    sibling_cfg.write_text(
        f'[embedding]\ncache_dir = "{cache.as_posix()}"\n'
        f'[[sources]]\npath = "{sibling.as_posix()}"\n'
    )
    assert load_settings(sibling_cfg, env={}).sources[0].path == sibling
