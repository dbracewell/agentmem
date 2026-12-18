import pytest

from agentmem.config import Settings
from agentmem.engine import MemoryEngine
from agentmem.gardener import jobs
from agentmem.gardener.jobs import CONTRADICTION_SWEEP, Job, job_names, register


@pytest.fixture
def engine(fixed_clock, hashing_embedder):
    with MemoryEngine.open(
        Settings(db_path=":memory:"), clock=fixed_clock, embedder=hashing_embedder
    ) as opened:
        yield opened


@pytest.fixture
def extra_jobs():
    saved = dict(jobs._REGISTRY)
    yield
    jobs._REGISTRY.clear()
    jobs._REGISTRY.update(saved)


def test_sweep_is_registered_first():
    assert job_names()[0] == CONTRADICTION_SWEEP


def test_run_once_writes_one_row_per_job(engine, extra_jobs):
    register(Job("second", lambda ctx: {"n": 3}))
    report = engine.run_gardener_once()
    assert [run.job for run in report.runs] == [
        CONTRADICTION_SWEEP,
        "dedup",
        "decay",
        "communities",
        "second",
    ]
    rows = engine._store.list_gardener_runs()
    assert len(rows) == 5
    assert all(row.finished_at and row.error is None for row in rows)
    assert {row.job: row.stats.get("n") for row in rows}["second"] == 3
    assert report.runs[0].stats["keys"] == 0


def test_failing_job_is_logged_and_others_run(engine, extra_jobs):
    def boom(ctx):
        raise RuntimeError("kaput")

    register(Job("boom", boom))
    register(Job("after", lambda ctx: {"ok": 1}))
    report = engine.run_gardener_once()
    by_job = {run.job: run for run in report.runs}
    assert by_job["boom"].error == "RuntimeError: kaput"
    assert by_job["after"].error is None and by_job["after"].stats["ok"] == 1
    assert len(engine._store.list_gardener_runs()) == 6


def test_selected_jobs_only_and_unknown_raises(engine):
    assert [r.job for r in engine.run_gardener_once([CONTRADICTION_SWEEP]).runs] == [
        CONTRADICTION_SWEEP
    ]
    with pytest.raises(ValueError, match="nope"):
        engine.run_gardener_once(["nope"])
    assert len(engine._store.list_gardener_runs()) == 1


def test_disabled_gardener_runs_nothing(fixed_clock, hashing_embedder):
    settings = Settings(db_path=":memory:", ablation={"disable_gardener": True})
    with MemoryEngine.open(settings, clock=fixed_clock, embedder=hashing_embedder) as engine:
        assert engine.run_gardener_once().runs == []
        assert engine._store.list_gardener_runs() == []
