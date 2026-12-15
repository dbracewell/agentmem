"""Extra checks for S-012 (`agentmem watch`), written independently of the engineer's tests."""

from agentmem.cli import build_parser, main

_HASHING = '[embedding]\nprovider = "hashing"\n'


def test_watch_is_a_known_command():
    assert hasattr(build_parser().parse_args(["watch"]), "run")


def test_watch_reports_missing_sources_before_touching_the_database(tmp_path, monkeypatch, capsys):
    """AC: `agentmem watch` with no configured sources exits 2 with a clear message."""
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "c.toml"
    config.write_text(f'db_path = "{tmp_path / "nope" / "memory.duckdb"}"\n' + _HASHING)
    assert main(["--config", str(config), "watch"]) == 2
    err = capsys.readouterr().err
    assert "no sources are configured" in err
    assert not (tmp_path / "nope").exists()  # the database was never opened


def test_watch_tolerates_a_source_that_is_missing(tmp_path, monkeypatch, capsys):
    """A configured source that does not exist is a warning, not a failure."""
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "a.md").write_text("hello there")
    config = tmp_path / "c.toml"
    config.write_text(
        f'db_path = "{tmp_path / "m.duckdb"}"\n'
        + _HASHING
        + f'[[sources]]\npath = "{notes}"\n[[sources]]\npath = "{tmp_path / "gone"}"\n'
    )

    def interrupt(self):
        raise KeyboardInterrupt

    monkeypatch.setattr("agentmem.cli.SourceWatcher.wait", interrupt)
    assert main(["--config", str(config), "watch"]) == 0
    out = capsys.readouterr().out
    assert "1 ingested" in out
    assert "2 source(s)" in out
    assert (tmp_path / "m.duckdb").exists()
