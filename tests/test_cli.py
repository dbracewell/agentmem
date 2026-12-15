import os
import subprocess
import sys

import pytest

from agentmem.cli import main
from agentmem.config import Settings, load_settings


def test_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])
    assert exit_info.value.code == 0
    assert "usage: agentmem" in capsys.readouterr().out


def test_no_arguments_prints_help(capsys):
    assert main([]) == 0
    assert "usage: agentmem" in capsys.readouterr().out


def test_unknown_argument_is_a_usage_error():
    with pytest.raises(SystemExit) as exit_info:
        main(["--nope"])
    assert exit_info.value.code == 2


def test_version_exits_zero(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.startswith("agentmem ")


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A working directory with a config that needs no model."""
    monkeypatch.chdir(tmp_path)
    for name in list(os.environ):
        if name.startswith("AGENTMEM_"):
            monkeypatch.delenv(name)
    (tmp_path / "agentmem.toml").write_text('[embedding]\nprovider = "hashing"\n')
    return tmp_path


def test_init_creates_database_and_config(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["init"]) == 0
    assert (tmp_path / ".agentmem" / "memory.duckdb").is_file()
    assert load_settings("agentmem.toml", env={}) == Settings()
    out = capsys.readouterr().out
    assert "created config" in out
    assert "created database" in out


def test_init_does_not_overwrite(project, capsys):
    config = project / "agentmem.toml"
    before = config.read_text()
    assert main(["init"]) == 0
    assert main(["init"]) == 0
    assert config.read_text() == before
    assert "kept existing database" in capsys.readouterr().out


def test_init_honours_config_and_db_flags(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["--config", "conf/my.toml", "--db", 'data/a "b".duckdb', "init"]) == 0
    assert (tmp_path / 'data/a "b".duckdb').is_file()
    settings = load_settings("conf/my.toml", env={})
    assert str(settings.db_path) == 'data/a "b".duckdb'
    assert not (tmp_path / "agentmem.toml").exists()


def test_ingest_files_and_directories_reports_counts(project, capsys):
    (project / "notes").mkdir()
    (project / "notes" / "a.md").write_text("alpha")
    (project / "b.txt").write_text("beta")
    assert main(["ingest", "notes", "b.txt"]) == 0
    out = capsys.readouterr().out
    assert "notes: 1 ingested, 0 unchanged" in out
    assert "b.txt: 1 ingested" in out
    assert main(["-v", "ingest", "notes"]) == 0
    assert "0 ingested, 1 unchanged" in capsys.readouterr().out


def test_ingest_missing_path_is_a_runtime_error_and_others_continue(project, capsys):
    (project / "a.md").write_text("alpha")
    assert main(["ingest", "nope", "a.md"]) == 1
    captured = capsys.readouterr()
    assert "no such file or directory" in captured.err
    assert "a.md: 1 ingested" in captured.out


def test_ingest_unsupported_file_is_a_runtime_error(project, capsys):
    (project / "a.png").write_bytes(b"x")
    assert main(["ingest", "a.png"]) == 1
    assert "unsupported file type" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [["ingest"], ["frobnicate"], ["init", "extra"]])
def test_usage_errors(argv):
    with pytest.raises(SystemExit) as exit_info:
        main(argv)
    assert exit_info.value.code == 2


def test_invalid_config_is_a_runtime_error(project, capsys):
    (project / "agentmem.toml").write_text("nonsense = 1\n")
    assert main(["ingest", "."]) == 1
    assert "invalid configuration" in capsys.readouterr().err


@pytest.mark.integration
def test_database_in_use(project, capsys):
    assert main(["init"]) == 0
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import duckdb, sys; c = duckdb.connect('.agentmem/memory.duckdb'); "
            "print('ready', flush=True); sys.stdin.read()",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout.readline().strip() == "ready"
        assert main(["ingest", "."]) == 1
        assert "database is in use" in capsys.readouterr().err
    finally:
        holder.communicate(timeout=30)
