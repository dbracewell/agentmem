from agentmem.cli import main


def test_watch_without_sources_exits_2(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "c.toml"
    config.write_text('db_path = ":memory:"\n[embedding]\nprovider = "hashing"\n')
    assert main(["--config", str(config), "watch"]) == 2
    assert "no sources are configured" in capsys.readouterr().err


def test_watch_reconciles_then_stops_on_interrupt(tmp_path, monkeypatch, capsys):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "a.md").write_text("hello")
    config = tmp_path / "c.toml"
    config.write_text(
        f'db_path = ":memory:"\n[embedding]\nprovider = "hashing"\n[[sources]]\npath = "{notes}"\n'
    )

    def interrupt(self):
        raise KeyboardInterrupt

    monkeypatch.setattr("agentmem.cli.SourceWatcher.wait", interrupt)
    assert main(["--config", str(config), "watch"]) == 0
    assert "1 ingested" in capsys.readouterr().out
