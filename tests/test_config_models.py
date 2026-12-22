import json

import pytest

from agentmem.config import (
    ConfigError,
    ModelSettings,
    Settings,
    load_settings,
    model_endpoints,
)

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
    without_key = load(tmp_path, BASE)
    settings = load(tmp_path, BASE + 'api_key = "sk-secret"\n')
    assert settings.models.judge.api_key is not None
    assert "sk-secret" not in repr(settings)
    assert "sk-secret" not in settings.config_hash()
    assert settings.config_hash() == without_key.config_hash()
    assert Settings().config_hash() != settings.config_hash()


def test_env_base_url_and_extra_body_merge_across_tables():
    env = {
        "AGENTMEM_MODELS__EXTRACTION__BASE_URL": "http://localhost:9123/v1",
        "AGENTMEM_MODELS__EXTRACTION__MODEL": "env-model",
        "AGENTMEM_MODELS__EXTRACTION__EXTRA_BODY": json.dumps({"a": 1, "nested": {"x": 1, "y": 2}}),
        "AGENTMEM_MODELS__JUDGE__EXTRA_BODY": json.dumps({"b": 2, "nested": {"y": 3}}),
    }
    models = load_settings(env=env).models
    for table in (models.gardener, models.synthesis, models.judge):
        assert table.base_url == "http://localhost:9123/v1"
        assert table.model == "env-model"
    assert models.judge.extra_body == {"a": 1, "b": 2, "nested": {"x": 1, "y": 3}}
    assert models.gardener.extra_body == {"a": 1, "nested": {"x": 1, "y": 2}}


def test_frontier_via_env_still_needs_its_own_model():
    base_env = {
        "AGENTMEM_MODELS__EXTRACTION__MODEL": "small",
        "AGENTMEM_MODELS__EXTRACTION__BASE_URL": "http://localhost:9000/v1",
        "AGENTMEM_MODELS__EXTRACTION__EXTRA_BODY": json.dumps({"a": 1}),
    }
    with pytest.raises(ConfigError, match=r"models\.frontier: .*'model' is required"):
        load_settings(
            env=base_env | {"AGENTMEM_MODELS__FRONTIER__EXTRA_BODY": json.dumps({"b": 2})}
        )
    models = load_settings(
        env=base_env
        | {
            "AGENTMEM_MODELS__FRONTIER__MODEL": "big",
            "AGENTMEM_MODELS__FRONTIER__EXTRA_BODY": json.dumps({"b": 2}),
        }
    ).models
    assert models.frontier is not None
    assert models.frontier.base_url == "http://localhost:9000/v1"
    assert models.frontier.model == "big"
    assert models.frontier.extra_body == {"a": 1, "b": 2}


def test_extra_body_size_boundary_and_non_finite_floats():
    overhead = len(json.dumps({"a": ""}).encode("utf-8"))
    exact = "x" * (8 * 1024 - overhead)
    assert ModelSettings(extra_body={"a": exact}).extra_body == {"a": exact}
    with pytest.raises(ConfigError, match="8192 bytes"):
        load_settings(
            env={}, overrides={"models": {"extraction": {"extra_body": {"a": exact + "x"}}}}
        )
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ConfigError, match="JSON-serialisable"):
            load_settings(env={}, overrides={"models": {"extraction": {"extra_body": {"x": bad}}}})


def test_extra_body_merges_across_file_and_env(tmp_path):
    text = BASE + "extra_body = { a = 1, nested = { x = 1, y = 2 } }\n"
    env = {
        "AGENTMEM_MODELS__EXTRACTION__EXTRA_BODY": json.dumps({"b": 2, "nested": {"y": 3, "z": 4}})
    }
    models = load(tmp_path, text, env=env).models
    expected = {"a": 1, "b": 2, "nested": {"x": 1, "y": 3, "z": 4}}
    assert models.extraction.extra_body == expected
    assert models.gardener.extra_body == expected
    assert models.synthesis.extra_body == expected
    assert models.judge.extra_body == expected


def test_model_endpoints_hold_no_secrets_or_full_urls(tmp_path):
    text = (
        "[models.extraction]\n"
        'base_url = "http://localhost:9000/v1/path?token=qq"\n'
        'model = "m"\napi_key = "sk-SECRET"\n'
        "[models.extraction.extra_body]\n"
        "chat_template_kwargs = { enable_thinking = false, s = 'VAL' }\n"
        "[models.frontier]\n"
        'base_url = "https://api.example.com/v1"\nmodel = "big"\n'
    )
    endpoints = model_endpoints(load(tmp_path, text))
    assert list(endpoints) == ["extraction", "gardener", "synthesis", "judge", "frontier"]
    assert endpoints["extraction"] == {
        "host": "localhost:9000",
        "model": "m",
        "timeout_seconds": 60.0,
        "max_tokens": 1024,
        "max_tokens_field": "max_tokens",
        "send_temperature": True,
        "extra_body_keys": ["chat_template_kwargs"],
    }
    assert endpoints["frontier"]["host"] == "api.example.com"
    assert endpoints["judge"]["extra_body_keys"] == ["chat_template_kwargs"]
    dumped = json.dumps(endpoints)
    for secret in ("SECRET", "qq", "VAL", "/v1", "http"):
        assert secret not in dumped


def test_model_endpoints_omit_unset_frontier(tmp_path):
    assert "frontier" not in model_endpoints(load(tmp_path, BASE))


def test_structured_output_setting(tmp_path):
    assert load(tmp_path, BASE).models.extraction.structured_output == "off"
    text = BASE + 'structured_output = "json_schema"\n'
    assert load(tmp_path, text).models.extraction.structured_output == "json_schema"
    with pytest.raises(ConfigError):
        load(tmp_path, BASE + 'structured_output = "xml"\n')


@pytest.mark.parametrize("key", ["Model", "MODEL", " model", "Stream\t", " MAX_TOKENS "])
def test_reserved_extra_body_keys_are_compared_normalised(key):
    overrides = {"models": {"extraction": {"extra_body": {key: 1}}}}
    with pytest.raises(ConfigError, match="reserved"):
        load_settings(overrides=overrides, env={})


def test_cli_exits_2_for_a_reserved_key(tmp_path):
    from agentmem.cli import main

    path = tmp_path / "agentmem.toml"
    path.write_text(BASE + "extra_body = { MODEL = 1 }\n")
    assert main(["--config", str(path), "query", "x"]) == 2


def _nested(depth):
    value = {"leaf": 1}
    for _ in range(depth):
        value = {"k": value}
    return value


def test_extra_body_depth_limit():
    ok = {"models": {"extraction": {"extra_body": _nested(28)}}}
    load_settings(overrides=ok, env={})
    for depth in (40, 1100):
        deep = {"models": {"extraction": {"extra_body": _nested(depth)}}}
        with pytest.raises(ConfigError):
            load_settings(overrides=deep, env={})


def test_merging_two_deep_tables_never_raises_recursion_error():
    deep = {"models": {"extraction": {"extra_body": _nested(1100)}}}
    env = {"AGENTMEM_MODELS__EXTRACTION__EXTRA_BODY": json.dumps(_nested(150))}
    with pytest.raises(ConfigError):
        load_settings(overrides=deep, env=env)


def test_nested_extra_body_is_not_shared_with_extraction(tmp_path):
    models = load(tmp_path, BASE + "extra_body = { n = { x = 1 } }\n").models
    models.gardener.extra_body["n"]["x"] = 99
    assert models.extraction.extra_body == {"n": {"x": 1}}
    assert models.judge.extra_body == {"n": {"x": 1}}


def test_extra_body_is_not_inherited_across_endpoints(tmp_path):
    text = (
        BASE
        + "extra_body = { a = 1 }\n"
        + '[models.judge]\nbase_url = "http://localhost:9999/v1"\n'
        + '[models.synthesis]\nbase_url = "http://localhost:9000/v1"\nextra_body = { b = 2 }\n'
    )
    models = load(tmp_path, text).models
    assert models.judge.extra_body == {}
    assert models.synthesis.extra_body == {"a": 1, "b": 2}
    assert models.gardener.extra_body == {"a": 1}


def test_implicit_file_may_not_set_extra_body(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    file = tmp_path / "agentmem.toml"
    file.write_text("[models.judge]\nextra_body = { a = 1 }\n")
    with pytest.raises(ConfigError, match="extra_body"):
        load_settings(env={})
    # Named explicitly, from env, or from overrides, it still loads.
    assert load_settings(file, env={}).models.judge.extra_body == {"a": 1}
    file.write_text("")
    env = {"AGENTMEM_MODELS__JUDGE__EXTRA_BODY": '{"a": 1}'}
    assert load_settings(env=env).models.judge.extra_body == {"a": 1}
    overrides = {"models": {"judge": {"extra_body": {"a": 1}}}}
    assert load_settings(overrides=overrides, env={}).models.judge.extra_body == {"a": 1}


def test_example_file_loads_implicitly(tmp_path, monkeypatch):
    from pathlib import Path

    example = Path(__file__).parent.parent / "agentmem.example.toml"
    (tmp_path / "agentmem.toml").write_text(example.read_text())
    monkeypatch.chdir(tmp_path)
    load_settings(env={})


@pytest.mark.parametrize("key", ["Model", "MODEL", " model"])
def test_reserved_extra_body_error_names_the_key_and_exits_2(tmp_path, capsys, key):
    from agentmem.cli import main

    with pytest.raises(ConfigError) as caught:
        load_settings(overrides={"models": {"extraction": {"extra_body": {key: 1}}}}, env={})
    assert key.strip() in str(caught.value)

    path = tmp_path / "named.toml"
    path.write_text(BASE + f'extra_body = {{ "{key}" = 1 }}\n')
    assert main(["--config", str(path), "query", "x"]) == 2
    assert key.strip() in capsys.readouterr().err


def _nested_list(depth):
    value = 1
    for _ in range(depth):
        value = [value]
    return value


def test_deeply_nested_extra_body_in_toml_inline_table_raises_config_error(tmp_path):
    toml_dict = tmp_path / "deep_dict.toml"
    toml_dict.write_text("[models.extraction]\nextra_body = " + "{ k = " * 400 + "1" + " }" * 400)
    with pytest.raises(ConfigError):
        load_settings(toml_dict, env={})


def test_deeply_nested_extra_body_dict_in_env_raises_config_error():
    env_dict = '{"a": ' + '{"k": ' * 500 + "1" + "}" * 500 + "}"
    with pytest.raises(ConfigError):
        load_settings(env={"AGENTMEM_MODELS__EXTRACTION__EXTRA_BODY": env_dict})


def test_deeply_nested_extra_body_list_in_toml_raises_config_error(tmp_path):
    toml_list = tmp_path / "deep_list.toml"
    toml_list.write_text(
        "[models.extraction]\nextra_body = { a = " + "[" * 500 + "1" + "]" * 500 + " }"
    )
    with pytest.raises(ConfigError):
        load_settings(toml_list, env={})


def test_deeply_nested_extra_body_list_in_env_raises_config_error():
    env_list = '{"a": ' + "[" * 500 + "1" + "]" * 500 + "}"
    with pytest.raises(ConfigError):
        load_settings(env={"AGENTMEM_MODELS__EXTRACTION__EXTRA_BODY": env_list})


def test_deeply_nested_extra_body_list_in_overrides_raises_config_error():
    with pytest.raises(ConfigError):
        load_settings(
            overrides={"models": {"extraction": {"extra_body": {"a": _nested_list(500)}}}},
            env={},
        )


def test_nested_extra_body_not_shared_when_inheriting_table_merges_own_key(tmp_path):
    text = (
        BASE
        + "extra_body = { n = { x = 1 }, items = [1, 2] }\n"
        + "[models.gardener]\nextra_body = { own = true }\n"
    )
    models = load(tmp_path, text).models
    models.gardener.extra_body["n"]["x"] = 42
    models.gardener.extra_body["items"].append(3)
    assert models.extraction.extra_body == {"n": {"x": 1}, "items": [1, 2]}
    assert models.judge.extra_body == {"n": {"x": 1}, "items": [1, 2]}


def test_extra_body_different_endpoint_with_own_key_and_unset_base_url(tmp_path):
    text = (
        BASE
        + "extra_body = { a = 1, nested = { x = 1, y = 2 } }\n"
        + '[models.judge]\nbase_url = "http://localhost:9999/v1"\nextra_body = { b = 2 }\n'
        + "[models.gardener]\nextra_body = { c = 3, nested = { y = 9 } }\n"
    )
    models = load(tmp_path, text).models
    assert models.judge.extra_body == {"b": 2}
    assert models.gardener.extra_body == {"a": 1, "c": 3, "nested": {"x": 1, "y": 9}}


@pytest.mark.parametrize(
    "section,extra_lines",
    [
        ("extraction", "extra_body = { a = 1 }\n"),
        ("gardener", "extra_body = {}\n"),
        ("synthesis", "extra_body = { a = 1 }\n"),
        ("judge", "extra_body = { a = 1 }\n"),
        ("frontier", 'model = "big"\nextra_body = { a = 1 }\n'),
    ],
)
def test_implicit_file_extra_body_exits_2_for_any_model_table(
    tmp_path, monkeypatch, capsys, section, extra_lines
):
    from agentmem.cli import main
    from agentmem.config import SettingsValidationError

    monkeypatch.chdir(tmp_path)
    file = tmp_path / "agentmem.toml"
    file.write_text(f"[models.{section}]\n{extra_lines}")

    with pytest.raises(SettingsValidationError, match=rf"models\.{section}\.extra_body is set"):
        load_settings(env={})

    assert main(["query", "x"]) == 2
    assert f"models.{section}.extra_body is set" in capsys.readouterr().err

    # Higher layers do not bypass the untrusted implicit-file rejection.
    with pytest.raises(SettingsValidationError, match=rf"models\.{section}\.extra_body is set"):
        load_settings(env={f"AGENTMEM_MODELS__{section.upper()}__EXTRA_BODY": '{"b": 2}'})
    with pytest.raises(SettingsValidationError, match=rf"models\.{section}\.extra_body is set"):
        load_settings(overrides={"models": {section: {"extra_body": {"b": 2}}}}, env={})


def test_explicit_config_cli_does_not_reject_extra_body_as_usage_error(tmp_path, monkeypatch):
    from agentmem.cli import main

    monkeypatch.chdir(tmp_path)
    file = tmp_path / "agentmem.toml"
    file.write_text(
        f'db_path = "{(tmp_path / "m.duckdb").as_posix()}"\n'
        '[embedding]\nprovider = "hashing"\n'
        "[models.judge]\nextra_body = { a = 1 }\n"
    )
    assert main(["--config", str(file), "query", "x"]) == 0


def test_extra_body_depth_boundary_and_direct_merge(tmp_path):
    from agentmem.config import _merge

    load_settings(overrides={"models": {"extraction": {"extra_body": _nested(31)}}}, env={})
    with pytest.raises(ConfigError):
        load_settings(overrides={"models": {"extraction": {"extra_body": _nested(32)}}}, env={})

    # File + env bypasses _drop_none so _merge / _check_inherited_depth handle both tables.
    path = tmp_path / "deep.toml"
    path.write_text("[models.extraction.extra_body." + ".".join(["k"] * 40) + "]\nleaf = 1\n")
    env = {"AGENTMEM_MODELS__EXTRACTION__EXTRA_BODY": json.dumps(_nested(40))}
    with pytest.raises(ConfigError):
        load_settings(path, env=env)

    deep = _nested(100)
    with pytest.raises(ConfigError):
        _merge(deep, deep)

    cyclic: dict = {}
    cyclic["k"] = cyclic
    with pytest.raises(ConfigError):
        load_settings(overrides={"models": {"extraction": {"extra_body": cyclic}}}, env={})


def test_nested_extra_body_is_not_shared_with_frontier(tmp_path):
    text = (
        BASE
        + "extra_body = { n = { x = 1 }, items = [1, 2] }\n"
        + '[models.frontier]\nmodel = "big"\n'
    )
    models = load(tmp_path, text).models
    assert models.frontier is not None
    models.frontier.extra_body["n"]["x"] = 77
    models.frontier.extra_body["items"].append(9)
    assert models.extraction.extra_body == {"n": {"x": 1}, "items": [1, 2]}
