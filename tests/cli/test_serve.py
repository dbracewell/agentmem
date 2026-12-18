import subprocess
import sys
import threading

import pytest

from agentmem.cli import main


def _config(tmp_path, db=":memory:", sources=False):
    path = tmp_path / "c.toml"
    text = f'db_path = "{db}"\n[embedding]\nprovider = "hashing"\n'
    if sources:
        notes = tmp_path / "notes"
        notes.mkdir(exist_ok=True)
        (notes / "a.md").write_text("hello")
        text += f'[[sources]]\npath = "{notes}"\n'
    path.write_text(text)
    return path


@pytest.fixture
def run_calls(monkeypatch):
    seen = {}

    def run(self, transport="stdio", **kwargs):
        seen["transport"] = transport
        seen["threads"] = {t.name for t in threading.enumerate()}

    monkeypatch.setattr("mcp.server.fastmcp.FastMCP.run", run)
    return seen


def test_serve_starts_background_threads_and_stops_them(tmp_path, monkeypatch, capsys, run_calls):
    monkeypatch.chdir(tmp_path)
    assert main(["--config", str(_config(tmp_path, sources=True)), "serve"]) == 0
    assert run_calls["transport"] == "stdio"
    assert "gardener" in run_calls["threads"]
    assert "agentmem-ingest" in run_calls["threads"]
    names = {t.name for t in threading.enumerate()}
    assert not {"gardener", "agentmem-ingest"} & names
    assert capsys.readouterr().out == ""


def test_serve_disable_gardener_starts_no_gardener(tmp_path, monkeypatch, capsys, run_calls):
    monkeypatch.chdir(tmp_path)
    config = str(_config(tmp_path))
    assert main(["--config", config, "--disable-gardener", "serve"]) == 0
    assert "gardener" not in run_calls["threads"]
    assert capsys.readouterr().out == ""


@pytest.mark.integration
def test_serve_on_locked_database_exits_1(tmp_path, monkeypatch, capsys, run_calls):
    monkeypatch.chdir(tmp_path)
    db = tmp_path / "m.duckdb"
    config = str(_config(tmp_path, db=str(db)))
    assert main(["--config", config, "init"]) == 0
    capsys.readouterr()
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import duckdb, sys; c = duckdb.connect(sys.argv[1]); "
            "print('ready', flush=True); sys.stdin.read()",
            str(db),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout.readline().strip() == "ready"
        assert main(["--config", config, "serve"]) == 1
        captured = capsys.readouterr()
        assert "database is in use by `agentmem serve`" in captured.err
        assert captured.out == ""
        assert "transport" not in run_calls
    finally:
        holder.communicate(timeout=30)
