import pytest

from agentmem.cli import main


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text('db_path = ":memory:"\n[embedding]\nprovider = "hashing"\n')
    return path


def test_missing_path_exits_1_naming_the_path(config, tmp_path, capsys):
    missing = tmp_path / "does-not-exist"
    assert main(["--config", str(config), "ingest", str(missing)]) == 1
    err = capsys.readouterr().err
    assert "does-not-exist" in err
    assert "Traceback" not in err


def test_unknown_user_exits_1(config, capsys):
    assert main(["--config", str(config), "ingest", "~nobodyxyz/x"]) == 1
    err = capsys.readouterr().err
    assert "~nobodyxyz/x" in err
    assert "RuntimeError" not in err
    assert "Traceback" not in err


def test_no_paths_exits_2(config, capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--config", str(config), "ingest"])
    assert stop.value.code == 2


def test_custom_config_in_directory_is_skipped(tmp_path, capsys):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "a.md").write_text("hello")
    custom = notes / "mine.md"
    custom.write_text('db_path = ":memory:"\n[embedding]\nprovider = "hashing"\n')
    assert main(["--config", str(custom), "ingest", str(notes)]) == 0
    assert "1 ingested" in capsys.readouterr().out


def test_valid_paths_still_ingested_when_another_is_bad(config, tmp_path, capsys):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "a.md").write_text("hello")
    code = main(
        ["--config", str(config), "ingest", str(tmp_path / "nope"), "~nobodyxyz/x", str(notes)]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "1 ingested" in captured.out
    assert "nope" in captured.err
