"""Tester follow-ups for S-022: thread survival after failures and prompt stop-event handling."""

import threading
import time
from datetime import timedelta

import pytest

from agentmem.config import Settings
from agentmem.extract.predicates import PredicateRegistry
from agentmem.gardener import jobs
from agentmem.gardener.jobs import Job, JobContext
from agentmem.gardener.scheduler import Gardener
from agentmem.store.duckdb_store import DuckDBStore


@pytest.fixture
def registry():
    saved = dict(jobs._REGISTRY)
    yield
    jobs._REGISTRY.clear()
    jobs._REGISTRY.update(saved)


def make(fixed_clock):
    store = DuckDBStore(":memory:", clock=fixed_clock, embed_model_id="m", embed_dim=3)
    settings = Settings(db_path=":memory:", gardener={"interval_seconds": 100, "idle_seconds": 10})
    ctx = JobContext(store, settings, PredicateRegistry.load())
    return store, ctx, Gardener(ctx, clock=fixed_clock, poll_seconds=0.01)


def wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_thread_keeps_running_after_a_failing_job(fixed_clock, registry):
    def boom(ctx):
        raise RuntimeError("kaput")

    jobs.register(Job("boom", boom))
    store, ctx, gardener = make(fixed_clock)
    gardener.start()
    try:
        assert gardener.running
        fixed_clock.advance(timedelta(seconds=100))
        assert wait_for(lambda: [r for r in store.list_gardener_runs("boom") if r.error])
        assert gardener.running, "a failing job stopped the scheduler thread"

        # start_run inserts the row before the job runs, so wait for both to be finished
        def finished_runs():
            return [r for r in store.list_gardener_runs("boom") if r.finished_at]

        fixed_clock.advance(timedelta(seconds=100))
        assert wait_for(lambda: len(finished_runs()) == 2)
        assert gardener.running, "the thread stopped after the first failing run"
        errors = [r.error for r in finished_runs()]
        assert errors == ["RuntimeError: kaput", "RuntimeError: kaput"]
        # the other jobs still ran and finished in the same ticks
        assert wait_for(
            lambda: (
                len(
                    [r for r in store.list_gardener_runs(jobs.CONTRADICTION_SWEEP) if r.finished_at]
                )
                == 2
            )
        )
        assert gardener.running, "the thread stopped after the first failing run"
        errors = [r.error for r in finished_runs()]
        assert errors == ["RuntimeError: kaput", "RuntimeError: kaput"]
        # the other jobs still ran and finished in the same ticks
        assert wait_for(
            lambda: (
                len(
                    [r for r in store.list_gardener_runs(jobs.CONTRADICTION_SWEEP) if r.finished_at]
                )
                == 2
            )
        )
    finally:
        gardener.stop()
        store.close()


def test_stop_event_stops_the_thread_without_gardener_stop(fixed_clock):
    store, ctx, gardener = make(fixed_clock)
    gardener.start()
    assert gardener.running
    started = time.monotonic()
    ctx.stop.set()
    assert wait_for(lambda: not gardener.running, timeout=2.0)
    assert time.monotonic() - started < 2.0
    store.close()


def test_stop_event_prevents_pending_batches(fixed_clock, registry):
    seen_batches = []

    def slow(ctx):
        for _ in range(200):
            if ctx.stop.is_set():
                return {"batches": len(seen_batches)}
            ctx.yield_between_batches()
            seen_batches.append(1)
        return {"batches": len(seen_batches)}

    jobs.register(Job("slow", slow))
    store, ctx, gardener = make(fixed_clock)

    def stopper():
        time.sleep(0.05)
        ctx.stop.set()

    threading.Thread(target=stopper).start()
    gardener.start()
    try:
        fixed_clock.advance(timedelta(seconds=100))
        assert wait_for(lambda: any(r.finished_at for r in store.list_gardener_runs("slow")))
        assert wait_for(lambda: not gardener.running, timeout=2.0)
        rows = store.list_gardener_runs("slow")
        assert len(rows) == 1
        assert rows[0].stats["batches"] < 200, "the job ignored the stop event"
    finally:
        gardener.stop()
        store.close()
