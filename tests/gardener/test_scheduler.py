import threading
import time
from datetime import timedelta

import pytest

from agentmem.config import Settings
from agentmem.extract.predicates import PredicateRegistry
from agentmem.gardener.jobs import JobContext
from agentmem.gardener.scheduler import Gardener
from agentmem.store.duckdb_store import DuckDBStore


def make(fixed_clock, **ablation):
    store = DuckDBStore(":memory:", clock=fixed_clock, embed_model_id="m", embed_dim=3)
    settings = Settings(
        db_path=":memory:",
        ablation=ablation,
        gardener={"interval_seconds": 100, "idle_seconds": 10},
    )
    ctx = JobContext(store, settings, PredicateRegistry.load())
    return store, Gardener(ctx, clock=fixed_clock, poll_seconds=0.01)


@pytest.fixture
def parts(fixed_clock):
    store, gardener = make(fixed_clock)
    yield store, gardener
    gardener.stop()
    store.close()


def test_interval_trigger(parts, fixed_clock):
    store, gardener = parts
    assert gardener.tick() is None
    fixed_clock.advance(timedelta(seconds=100))
    assert len(gardener.tick().runs) == 3  # contradiction_sweep, dedup and communities
    assert gardener.tick() is None
    assert len(store.list_gardener_runs()) == 3


def test_idle_trigger_needs_activity_then_quiet(parts, fixed_clock):
    _, gardener = parts
    fixed_clock.advance(timedelta(seconds=5))
    assert gardener.tick() is None
    gardener.notify_activity()
    fixed_clock.advance(timedelta(seconds=5))
    assert gardener.tick() is None
    fixed_clock.advance(timedelta(seconds=5))
    assert gardener.tick() is not None
    fixed_clock.advance(timedelta(seconds=20))
    assert gardener.tick() is None


def test_disabled_never_runs(fixed_clock):
    store, gardener = make(fixed_clock, disable_gardener=True)
    fixed_clock.advance(timedelta(seconds=1000))
    assert gardener.tick() is None
    gardener.start()
    assert not gardener.running
    assert store.list_gardener_runs() == []
    store.close()


def test_thread_stops_promptly(parts):
    _, gardener = parts
    gardener.start()
    assert gardener.running
    started = time.monotonic()
    gardener.stop()
    assert time.monotonic() - started < 2
    assert not gardener.running
    assert threading.active_count() >= 1


def test_tick_survives_a_failing_run(parts, fixed_clock, monkeypatch):
    _, gardener = parts

    def boom(*args, **kwargs):
        raise RuntimeError("x")

    monkeypatch.setattr("agentmem.gardener.scheduler.run_jobs", boom)
    fixed_clock.advance(timedelta(seconds=100))
    assert gardener.tick() is None
