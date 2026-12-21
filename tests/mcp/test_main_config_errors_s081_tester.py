"""Tester checks for S-081: `mcp_server.main` exits 2 with a one-line redacted error."""

import os
import subprocess
import sys

import pytest

from agentmem import mcp_server


@pytest.fixture
def clean_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in list(os.environ):
        if name.startswith("AGENTMEM_"):
            monkeypatch.delenv(name)
    return tmp_path


def _assert_clean_exit_2(capsys, *, forbidden: tuple[str, ...] = ()) -> str:
    captured = capsys.readouterr()
    assert captured.out == ""
    lines = captured.err.strip().splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("agentmem: error: ")
    assert "Traceback" not in captured.err
    for secret in forbidden:
        assert secret not in captured.err
    return lines[0]


@pytest.mark.parametrize(
    ("env", "forbidden"),
    [
        pytest.param(
            {
                "AGENTMEM_MODELS__EXTRACTION__MODEL": "m",
                "AGENTMEM_MODELS__EXTRACTION__BASE_URL": "http://user:hunter2@localhost:1/v1",
            },
            ("hunter2",),
            id="env-url-userinfo-secret",
        ),
        pytest.param(
            {
                "AGENTMEM_MODELS__EXTRACTION__MODEL": "m",
                "AGENTMEM_MODELS__EXTRACTION__API_KEY_ENV": "sk-hunter2 not a name",
            },
            ("hunter2",),
            id="env-api-key-env-secret",
        ),
        pytest.param(
            {"AGENTMEM_MODELS__FRONTIER__BASE_URL": "http://localhost:1/v1"},
            (),
            id="env-frontier-missing-model",
        ),
        pytest.param(
            {
                "AGENTMEM_MODELS__EXTRACTION__MODEL": "m",
                "AGENTMEM_MODELS__EXTRACTION__API_KEY_ENV": "S081_DEFINITELY_UNSET_VAR",
            },
            (),
            id="env-unset-api-key-env",
        ),
        pytest.param(
            {
                "AGENTMEM_MODELS__EXTRACTION__MODEL": "m",
                "AGENTMEM_MODELS__EXTRACTION__BASE_URL": "https://models.example.test/v1",
            },
            ("models.example.test",),
            id="env-non-loopback-without-key",
        ),
        pytest.param(
            {"AGENTMEM_MODELS__EXTRACTION": '{"api_key": "hunter2'},
            ("hunter2",),
            id="env-bad-json-secret",
        ),
    ],
)
def test_mcp_main_env_config_errors_exit_2_single_line(
    clean_dir, monkeypatch, capsys, env, forbidden
):
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(SystemExit) as exit_info:
        mcp_server.main()
    assert exit_info.value.code == 2
    _assert_clean_exit_2(capsys, forbidden=forbidden)


@pytest.mark.parametrize(
    ("toml", "forbidden"),
    [
        pytest.param(
            '[models.extraction]\nmodel = "m"\napi_key = 999888777\n',
            ("999888777",),
            id="file-api-key-wrong-type",
        ),
        pytest.param(
            '[models.extraction]\nbase_url = "http://user:hunter2@localhost:1/v1"\n'
            'api_key_env = "sk-hunter2 bad"\n',
            ("hunter2",),
            id="file-multiple-model-errors-collapsed",
        ),
        pytest.param(
            '[embedding]\nprovider = "hashing"\n'
            '[models.extraction]\nbase_url = "http://localhost:9/v1?token=hunter2"\n',
            ("hunter2",),
            id="file-url-query-secret",
        ),
        pytest.param(
            "nonsense = 1\n",
            (),
            id="file-unknown-key",
        ),
        pytest.param(
            '[models.extraction\napi_key = "hunter2"\n',
            ("hunter2",),
            id="file-malformed-toml-secret",
        ),
        pytest.param(
            '[models.extraction]\nbase_url = "https://models.example.test/v1"\n'
            'api_key = "hunter2"\n',
            ("hunter2", "models.example.test"),
            id="file-untrusted-implicit-secret",
        ),
    ],
)
def test_mcp_main_file_config_errors_exit_2_single_line(clean_dir, capsys, toml, forbidden):
    (clean_dir / "agentmem.toml").write_text(toml)
    with pytest.raises(SystemExit) as exit_info:
        mcp_server.main()
    assert exit_info.value.code == 2
    _assert_clean_exit_2(capsys, forbidden=forbidden)


@pytest.mark.integration
def test_mcp_module_subprocess_exits_2_on_invalid_config(clean_dir):
    env = {k: v for k, v in os.environ.items() if not k.startswith("AGENTMEM_")}
    env["AGENTMEM_MODELS__EXTRACTION__MODEL"] = "m"
    env["AGENTMEM_MODELS__EXTRACTION__BASE_URL"] = "http://user:hunter2@localhost:1/v1"
    result = subprocess.run(
        [sys.executable, "-m", "agentmem.mcp_server"],
        cwd=clean_dir,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert result.stdout == ""
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("agentmem: error: ")
    assert "hunter2" not in result.stderr
    assert "Traceback" not in result.stderr
