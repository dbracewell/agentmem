from agentmem.cli import main


def config(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text('db_path = ":memory:"\n[embedding]\nprovider = "hashing"\n')
    return str(path)


def test_garden_once_prints_summary(tmp_path, capsys):
    assert main(["--config", config(tmp_path), "garden", "--once"]) == 0
    assert "contradiction_sweep: ok" in capsys.readouterr().out


def test_garden_single_job(tmp_path, capsys):
    assert main(["--config", config(tmp_path), "garden", "--job", "contradiction_sweep"]) == 0
    assert "contradiction_sweep" in capsys.readouterr().out


def test_garden_unknown_job_exits_2(tmp_path, capsys):
    assert main(["--config", config(tmp_path), "garden", "--job", "nope"]) == 2
    assert "unknown job nope" in capsys.readouterr().err


def test_garden_disabled_runs_nothing(tmp_path, capsys):
    assert main(["--config", config(tmp_path), "--disable-gardener", "garden", "--once"]) == 0
    out = capsys.readouterr().out
    assert "disabled" in out and "contradiction_sweep" not in out
