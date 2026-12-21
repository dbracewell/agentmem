"""S-022 acceptance checks for ``agentmem garden``, written independently of the engineer's."""

import pytest

from agentmem.cli import main
from agentmem.config import load_settings
from agentmem.engine import MemoryEngine
from agentmem.gardener import jobs
from agentmem.gardener.jobs import CONTRADICTION_SWEEP, Job

RAN: list[str] = []


@pytest.fixture
def registry():
    saved = dict(jobs._REGISTRY)
    RAN.clear()
    yield
    jobs._REGISTRY.clear()
    jobs._REGISTRY.update(saved)
    RAN.clear()


@pytest.fixture
def config(tmp_path):
    def write(extra: str = "") -> str:
        path = tmp_path / "garden.toml"
        path.write_text(
            'db_path = "@DB@"\n[embedding]\nprovider = "hashing"\n'.replace(
                "@DB@", str(tmp_path / "garden.db")
            )
            + extra
        )
        return str(path)

    return write


def runs(config_path):
    """The ``gardener_runs`` rows of the database that the CLI command used."""
    with MemoryEngine.open(load_settings(config_path)) as engine:
        return list(engine._store.list_gardener_runs())


def test_once_exits_0_and_prints_one_summary_line_per_job(config, registry, capsys):
    jobs.register(Job("audit", lambda ctx: RAN.append("audit") or {"rows": 7}))

    assert main(["--config", config(), "garden", "--once"]) == 0

    out = capsys.readouterr().out
    assert "contradiction_sweep: ok (" in out
    assert "audit: ok (" in out and "rows=7" in out
    assert RAN == ["audit"]
    assert sorted(row.job for row in runs(config())) == sorted(
        ["audit", "dedup", "decay", "communities", CONTRADICTION_SWEEP]
    )


def test_repeated_job_option_runs_only_those_jobs(config, registry, capsys):
    jobs.register(Job("audit", lambda ctx: RAN.append("audit") or {}))
    jobs.register(Job("skipped", lambda ctx: RAN.append("skipped") or {}))

    assert main(["--config", config(), "garden", "--job", "audit"]) == 0

    out = capsys.readouterr().out
    assert "audit: ok (" in out
    assert "skipped" not in out and CONTRADICTION_SWEEP not in out
    assert RAN == ["audit"]
    assert [row.job for row in runs(config())] == ["audit"]


def test_unknown_job_exits_2_before_the_database_is_touched(config, registry, capsys):
    jobs.register(Job("audit", lambda ctx: RAN.append("audit") or {}))

    assert main(["--config", config(), "garden", "--job", "audit", "--job", "nope"]) == 2

    assert "nope" in capsys.readouterr().err
    assert RAN == [], "an unknown job name was caught after jobs had started"
    assert runs(config()) == []


def test_disable_gardener_flag_runs_no_jobs_and_writes_no_rows(config, registry, capsys):
    jobs.register(Job("audit", lambda ctx: RAN.append("audit") or {}))

    assert main(["--config", config(), "--disable-gardener", "garden", "--once"]) == 0

    out = capsys.readouterr().out
    assert "disabled" in out
    assert CONTRADICTION_SWEEP not in out and "audit" not in out
    assert RAN == []
    assert runs(config()) == []


def test_disable_gardener_ablation_in_the_config_file(config, registry, capsys):
    jobs.register(Job("audit", lambda ctx: RAN.append("audit") or {}))
    path = config("[ablation]\ndisable_gardener = true\n")

    assert main(["--config", path, "garden", "--once"]) == 0

    assert RAN == []
    assert "disabled" in capsys.readouterr().out
    assert runs(path) == []


def test_a_failing_job_is_reported_and_the_command_fails(config, registry, capsys):
    def boom(ctx):
        raise RuntimeError("kaput")

    jobs.register(Job("boom", boom))

    assert main(["--config", config(), "garden", "--job", "boom"]) == 1

    out = capsys.readouterr().out
    assert "boom: FAILED" in out and "RuntimeError: kaput" in out
    [row] = [row for row in runs(config()) if row.job == "boom"]
    assert row.error == "RuntimeError: kaput" and row.finished_at is not None
