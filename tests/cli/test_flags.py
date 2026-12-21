import pytest

from agentmem import cli
from agentmem.cli import main
from agentmem.config import TieringMode


def config(tmp_path, extra=""):
    path = tmp_path / "c.toml"
    path.write_text(f'db_path = ":memory:"\n[embedding]\nprovider = "hashing"\n{extra}')
    return str(path)


def parse(*argv):
    return cli.build_parser().parse_args(argv)


def test_invalid_tiering_mode_exits_2(tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--config", config(tmp_path), "--tiering-mode", "huge", "garden"])
    assert exit_info.value.code == 2
    assert "--tiering-mode" in capsys.readouterr().err


def test_flags_override_the_toml(tmp_path):
    extra = '[ablation]\ntiering_mode = "tiered"\n'
    args = parse("--config", config(tmp_path, extra), "--tiering-mode", "frontier-only", "garden")
    settings = cli._load(args)
    assert settings.ablation.tiering_mode is TieringMode.FRONTIER_ONLY


def test_flags_override_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTMEM_ABLATION__TIERING_MODE", "tiered")
    args = parse("--config", config(tmp_path), "--tiering-mode", "all-small", "garden")
    assert cli._load(args).ablation.tiering_mode is TieringMode.ALL_SMALL


def test_unset_flags_keep_toml_values(tmp_path):
    extra = "[ablation]\noverwrite_only = true\n"
    settings = cli._load(parse("--config", config(tmp_path, extra), "garden"))
    assert settings.ablation.overwrite_only
    assert not settings.ablation.disable_gardener


def test_overwrite_only_flag_sets_the_ablation(tmp_path):
    settings = cli._load(parse("--config", config(tmp_path), "--overwrite-only", "garden"))
    assert settings.ablation.overwrite_only


def test_one_cli_ablation_flag_keeps_other_toml_values(tmp_path):
    extra = '[ablation]\ntiering_mode = "tiered"\ndisable_gardener = true\n'
    args = parse("--config", config(tmp_path, extra), "--overwrite-only", "garden")
    settings = cli._load(args)
    assert settings.ablation.overwrite_only
    assert settings.ablation.tiering_mode is TieringMode.TIERED
    assert settings.ablation.disable_gardener


def test_disable_gardener_comes_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTMEM_ABLATION__DISABLE_GARDENER", "true")
    settings = cli._load(parse("--config", config(tmp_path), "garden"))
    assert settings.ablation.disable_gardener
    assert not settings.ablation.overwrite_only


def test_garden_runs_with_overwrite_only(tmp_path, capsys):
    assert main(["--config", config(tmp_path), "--overwrite-only", "garden"]) == 0
    assert "contradiction_sweep: ok" in capsys.readouterr().out
