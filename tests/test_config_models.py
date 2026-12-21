import json

import pytest

from agentmem.config import ConfigError, Settings, load_settings

BASE = """
[models.extraction]
base_url = "http://localhost:9000/v1"
model = "big-local"
timeout_seconds = 120
"""


def load(tmp_path, text, env=None):
    path = tmp_path / "agentmem.toml"
    path.write_text(text)
    return load_settings(path, env=env or {})


def test_unset_tables_inherit_from_extraction(tmp_path):
    models = load(tmp_path, BASE).models
    for table in (models.gardener, models.synthesis, models.judge):
        assert table.base_url == "http://localhost:9000/v1"
        assert table.model == "big-local"
        assert table.timeout_seconds == 120
    assert models.frontier is None


def test_own_key_wins_over_inherited(tmp_path):
    models = load(tmp_path, BASE + '\n[models.judge]\nmodel = "judge-m"\n').models
    assert models.judge.model == "judge-m"
    assert models.judge.base_url == "http://localhost:9000/v1"
    assert models.synthesis.model == "big-local"


def test_inheritance_through_environment(tmp_path):
    env = {
        "AGENTMEM_MODELS__EXTRACTION__MODEL": "env-model",
        "AGENTMEM_MODELS__EXTRACTION__TIMEOUT_SECONDS": "90",
        "AGENTMEM_MODELS__EXTRACTION__EXTRA_BODY": json.dumps({"a": {"b": 1}}),
    }
    models = load_settings(env=env).models
    assert models.gardener.model == "env-model"
    assert models.judge.timeout_seconds == 90
    assert models.synthesis.extra_body == {"a": {"b": 1}}


def test_frontier_still_needs_its_own_model(tmp_path):
    with pytest.raises(ConfigError):
        load(tmp_path, BASE + "\n[models.frontier]\nmax_tokens = 100\n")
    models = load(tmp_path, BASE + '\n[models.frontier]\nmodel = "f"\n').models
    assert models.frontier is not None
    assert models.frontier.model == "f"
    assert models.frontier.timeout_seconds == 120


def test_credentials_not_inherited_by_another_endpoint(tmp_path):
    text = (
        BASE
        + '\napi_key = "sk-x"\n[models.frontier]\nmodel = "f"\nbase_url = "https://x.example/v1"\n'
    )
    models = load(tmp_path, text).models
    assert models.synthesis.api_key is not None
    assert models.frontier is not None
    assert models.frontier.api_key is None


@pytest.mark.parametrize(
    "key", ["model", "messages", "max_tokens", "temperature", "response_format", "stream"]
)
def test_reserved_extra_body_keys_fail(tmp_path, key):
    with pytest.raises(ConfigError):
        load(tmp_path, BASE + f"extra_body = {{ {key} = 1 }}\n")


def test_extra_body_must_be_small_and_serialisable(tmp_path):
    with pytest.raises(ConfigError):
        load(tmp_path, BASE + f'extra_body = {{ big = "{"x" * 9000}" }}\n')
    with pytest.raises(ConfigError):
        load(tmp_path, BASE + "extra_body = { d = 1979-05-27 }\n")


def test_extra_body_merges_key_by_key(tmp_path):
    text = BASE + (
        "extra_body = { a = 1, nested = { x = 1, y = 2 } }\n"
        "[models.judge]\nextra_body = { b = 2, nested = { y = 3 } }\n"
    )
    models = load(tmp_path, text).models
    assert models.judge.extra_body == {"a": 1, "b": 2, "nested": {"x": 1, "y": 3}}
    assert models.gardener.extra_body == {"a": 1, "nested": {"x": 1, "y": 2}}


def test_keys_stay_out_of_hash_and_repr(tmp_path):
    settings = load(tmp_path, BASE + 'api_key = "sk-secret"\n')
    assert settings.models.judge.api_key is not None
    assert "sk-secret" not in repr(settings)
    assert "sk-secret" not in settings.config_hash()
    assert Settings().config_hash() != settings.config_hash()
