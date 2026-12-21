"""The engine feeds ``Gardener.notify_activity`` so the idle trigger can fire (S-072)."""

from datetime import timedelta

import pytest

from agentmem.config import Settings
from agentmem.engine import MemoryEngine


@pytest.fixture
def idle_engine(fixed_clock, hashing_embedder):
    settings = Settings(
        db_path=":memory:", gardener={"interval_seconds": 100000, "idle_seconds": 10}
    )
    with MemoryEngine.open(settings, clock=fixed_clock, embedder=hashing_embedder) as engine:
        yield engine


def test_each_operation_notifies_once(idle_engine, tmp_path):
    calls = []
    idle_engine._activity_callback = lambda: calls.append(1)
    note = tmp_path / "a.md"
    note.write_text("Ada works at Acme.")
    idle_engine.ingest_path(tmp_path)
    assert len(calls) == 1
    idle_engine.add_observation("Bob likes tea.")
    assert len(calls) == 2
    idle_engine.search("tea")
    assert len(calls) == 3


def test_gardener_attached_gets_the_callback(idle_engine, monkeypatch):
    gardener = idle_engine.gardener()
    seen = []
    monkeypatch.setattr(gardener, "notify_activity", lambda: seen.append(1))
    idle_engine._activity_callback = gardener.notify_activity
    idle_engine.search("anything")
    assert seen == [1]


def test_without_gardener_nothing_changes(idle_engine):
    assert idle_engine._activity_callback is None
    idle_engine.add_observation("Bob likes tea.")
    assert idle_engine.search("tea") is not None


def test_failed_validation_does_not_notify(idle_engine):
    calls = []
    idle_engine._activity_callback = lambda: calls.append(1)
    with pytest.raises(ValueError):
        idle_engine.add_observation("  ")
    with pytest.raises(ValueError):
        idle_engine.search("x", k=0)
    assert calls == []


def test_a_failing_callback_does_not_break_the_call(idle_engine):
    def boom():
        raise RuntimeError("x")

    idle_engine._activity_callback = boom
    assert idle_engine.search("tea") is not None


def test_idle_trigger_fires_after_activity_then_idle(idle_engine, fixed_clock):
    gardener = idle_engine.gardener()
    assert gardener.tick() is None
    fixed_clock.advance(timedelta(seconds=1))  # activity must come after the last run
    idle_engine.search("tea")
    fixed_clock.advance(timedelta(seconds=5))
    assert gardener.tick() is None
    fixed_clock.advance(timedelta(seconds=5))
    assert gardener.tick() is not None
