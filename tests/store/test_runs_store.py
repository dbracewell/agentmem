from datetime import UTC, datetime, timedelta

import pytest

from agentmem.config import RunManifest, Settings
from agentmem.models import Community
from agentmem.store.base import StoreError
from agentmem.store.duckdb_store import DuckDBStore


@pytest.fixture
def store(fixed_clock):
    with DuckDBStore(":memory:", clock=fixed_clock, embed_model_id="m", embed_dim=3) as opened:
        yield opened


def community(fixed_clock, **extra):
    fields = {
        "member_ids": ["ent_1", "ent_2"],
        "summary": "Ada and Bob",
        "summary_model": "small",
        "member_hash": "h1",
        "embedding": [1.0, 0.0, 0.0],
        "updated_at": fixed_clock.now(),
    }
    return Community(**{**fields, **extra})


def test_communities_round_trip_and_upsert(store, fixed_clock):
    first = community(fixed_clock, level=0)
    second = community(fixed_clock, level=1, embedding=None, member_ids=[])
    store.upsert_community(first)
    store.upsert_community(second)
    assert store.list_communities() == sorted(
        [first, second], key=lambda c: (c.level, c.community_id)
    )
    assert store.list_communities(level=1) == [second]

    fixed_clock.advance(timedelta(hours=1))
    changed = first.model_copy(
        update={"summary": "new", "member_ids": ["ent_3"], "updated_at": fixed_clock.now()}
    )
    store.upsert_community(changed)
    assert store.list_communities(level=0) == [changed]
    assert len(store.list_communities()) == 2
    assert store.graph_stats().communities == 2


def test_community_embedding_length_checked(store, fixed_clock):
    with pytest.raises(StoreError):
        store.upsert_community(community(fixed_clock, embedding=[1.0]))


def test_search_communities(store, fixed_clock):
    near = community(fixed_clock, summary="near", embedding=[1.0, 0.1, 0.0])
    far = community(fixed_clock, summary="far", embedding=[0.0, 1.0, 0.0], level=1)
    store.upsert_community(near)
    store.upsert_community(far)
    store.upsert_community(community(fixed_clock, embedding=None))
    hits = store.search_communities([1.0, 0.0, 0.0], 5)
    assert [h.community.summary for h in hits] == ["near", "far"]
    assert hits[0].score > hits[1].score
    assert hits[0].community.community_id == near.community_id
    assert [h.community.summary for h in store.search_communities([1.0, 0.0, 0.0], 1)] == ["near"]
    assert [h.community for h in store.search_communities([1, 0, 0], 5, level=1)] == [far]
    assert store.search_communities([0.0, 0.0, 0.0], 5) == []
    with pytest.raises(StoreError):
        store.search_communities([1.0], 5)


def test_gardener_run_start_and_finish(store, fixed_clock):
    run = store.start_run("merge")
    assert run.finished_at is None
    assert store.list_gardener_runs() == [run]

    fixed_clock.advance(timedelta(minutes=5))
    stats = {"merged": 2, "nested": {"ids": ["a", "b"]}}
    finished = store.finish_run(run.run_id, stats)
    assert finished.finished_at == fixed_clock.now()
    assert finished.stats == stats
    assert store.list_gardener_runs() == [finished]
    assert store.list_gardener_runs("merge") == [finished]
    assert store.list_gardener_runs("other") == []

    with pytest.raises(StoreError):
        store.finish_run(run.run_id)
    with pytest.raises(StoreError):
        store.finish_run("grd_missing")


def test_gardener_run_error_and_ordering(store, fixed_clock):
    old = store.start_run("decay")
    fixed_clock.advance(timedelta(hours=1))
    new = store.start_run("merge")
    failed = store.finish_run(new.run_id, error="boom")
    assert failed.error == "boom"
    assert failed.stats == {}
    assert [r.run_id for r in store.list_gardener_runs()] == [new.run_id, old.run_id]
    assert [r.run_id for r in store.list_gardener_runs(limit=1)] == [new.run_id]


def manifest(run_id, hour=0):
    return RunManifest(
        run_id=run_id,
        started_at=datetime(2025, 1, 1, hour, tzinfo=UTC),
        config_hash="abc",
        flags=Settings().ablation.model_copy(update={"overwrite_only": True}),
        model_ids={"extraction": "small"},
        seed=7,
        git_sha="deadbeef",
    )


def test_run_manifest_round_trip(store):
    first, second = manifest("run_1", 1), manifest("run_2", 2)
    store.insert_run_manifest(first)
    store.insert_run_manifest(second)
    assert store.get_run("run_1") == first
    assert store.get_run("run_1").flags.overwrite_only is True
    assert store.list_runs() == [second, first]
    assert store.list_runs(limit=1) == [second]
    with pytest.raises(StoreError):
        store.insert_run_manifest(first)
