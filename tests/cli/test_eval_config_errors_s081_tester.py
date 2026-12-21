"""Tester checks for S-081: `agentmem eval` exits 2 with a one-line redacted error on bad models."""

import os

import pytest

from agentmem.cli import main

MODEL_CASES = [
    pytest.param(
        '[models.extraction]\nmodel = "m"\nbase_url = "http://user:hunter2@localhost:1/v1"\n',
        "hunter2",
        id="url-userinfo-secret",
    ),
    pytest.param(
        '[models.extraction]\nmodel = "m"\napi_key_env = "sk-hunter2 not a name"\n',
        "hunter2",
        id="api-key-env-secret",
    ),
    pytest.param(
        '[models.frontier]\nbase_url = "http://localhost:1/v1"\n',
        None,
        id="frontier-missing-model",
    ),
    pytest.param(
        '[models.extraction]\nmodel = "m"\napi_key = 999888777\n',
        "999888777",
        id="api-key-wrong-type",
    ),
    pytest.param(
        '[models.extraction]\nbase_url = "http://user:hunter2@localhost:1/v1"\n'
        'api_key_env = "sk-hunter2 bad"\n',
        "hunter2",
        id="multiple-model-errors-collapsed",
    ),
]


@pytest.fixture
def clean_env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in list(os.environ):
        if name.startswith("AGENTMEM_"):
            monkeypatch.delenv(name)
    return tmp_path


@pytest.mark.parametrize(("body", "secret"), MODEL_CASES)
@pytest.mark.parametrize("placement", ["subcommand", "global"])
def test_eval_invalid_model_config_exits_2_single_line(clean_env, capsys, body, secret, placement):
    cfg = clean_env / "bad.toml"
    cfg.write_text(body)
    argv = (
        ["eval", "longmemeval", "--config", str(cfg)]
        if placement == "subcommand"
        else ["--config", str(cfg), "eval", "longmemeval"]
    )
    assert main(argv) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    lines = captured.err.strip().splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("agentmem: error: ")
    assert "Traceback" not in captured.err
    if secret is not None:
        assert secret not in captured.err


def test_eval_subcommand_config_overrides_valid_global_config(clean_env, capsys):
    good = clean_env / "good.toml"
    good.write_text('[embedding]\nprovider = "hashing"\n')
    bad = clean_env / "bad.toml"
    bad.write_text(
        '[models.extraction]\nmodel = "m"\nbase_url = "http://user:hunter2@localhost:1/v1"\n'
    )
    assert main(["--config", str(good), "eval", "longmemeval", "--config", str(bad)]) == 2
    err = capsys.readouterr().err
    assert len(err.strip().splitlines()) == 1
    assert "hunter2" not in err
    assert "Traceback" not in err


def test_eval_non_model_config_error_stays_exit_1(clean_env, capsys):
    cfg = clean_env / "non_model.toml"
    cfg.write_text("nonsense = 1\n")
    assert main(["eval", "longmemeval", "--config", str(cfg)]) == 1
    err = capsys.readouterr().err
    assert "invalid configuration" in err
    assert "Traceback" not in err
