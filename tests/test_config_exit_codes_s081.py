"""Configuration errors exit 2 without a traceback or secrets (S-081)."""

import pytest

from agentmem import mcp_server
from agentmem.cli import main

BAD_MODELS = '[models.extraction]\nmodel = "m"\nbase_url = "http://user:hunter2@localhost:1/v1"\n'


def test_eval_invalid_config_exits_2(tmp_path, capsys):
    config = tmp_path / "cfg.toml"
    config.write_text(BAD_MODELS)
    assert main(["eval", "longmemeval", "--config", str(config)]) == 2
    err = capsys.readouterr().err
    assert "hunter2" not in err
    assert "Traceback" not in err
    assert len(err.strip().splitlines()) == 1


def test_mcp_main_invalid_config_exits_2(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AGENTMEM_CONFIG", str(tmp_path / "x.toml"))
    monkeypatch.setenv("AGENTMEM_MODELS__EXTRACTION__MODEL", "m")
    monkeypatch.setenv(
        "AGENTMEM_MODELS__EXTRACTION__BASE_URL", "http://user:hunter2@localhost:1/v1"
    )
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exit_info:
        mcp_server.main()
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert "hunter2" not in err
    assert "Traceback" not in err
    assert len(err.strip().splitlines()) == 1
