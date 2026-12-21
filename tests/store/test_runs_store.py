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


def test_delete_community(store, fixed_clock):
    keep = community(fixed_clock, community_id="com_keep")
    drop = community(fixed_clock, community_id="com_drop")
    store.upsert_community(keep)
    store.upsert_community(drop)
    assert store.delete_community("com_drop") is True
    assert store.delete_community("com_drop") is False
    assert store.list_communities() == [keep]
    assert store.search_communities([1.0, 0.0, 0.0], 5)[0].community.community_id == "com_keep"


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
    assert store.list_runs(limit=0) == []
    with pytest.raises(ValueError, match="negative"):
        store.list_runs(limit=-1)
    with pytest.raises(StoreError):
        store.insert_run_manifest(first)


def test_search_communities_edge_cases(store, fixed_clock):
    c_b = community(fixed_clock, community_id="com_b", level=0, embedding=[1.0, 0.0, 0.0])
    c_a = community(fixed_clock, community_id="com_a", level=0, embedding=[1.0, 0.0, 0.0])
    zero = community(fixed_clock, community_id="com_z", level=0, embedding=[0.0, 0.0, 0.0])
    lvl1 = community(fixed_clock, community_id="com_1", level=1, embedding=[1.0, 0.0, 0.0])
    for item in (c_b, c_a, zero, lvl1):
        store.upsert_community(item)

    hits_lvl0 = store.search_communities([1.0, 0.0, 0.0], 5, level=0)
    assert [h.community.community_id for h in hits_lvl0] == ["com_a", "com_b"]
    assert store.search_communities([1.0, 0.0, 0.0], 0) == []
    with pytest.raises(ValueError, match="negative"):
        store.search_communities([1.0, 0.0, 0.0], -1)
    with pytest.raises(StoreError, match="finite"):
        store.search_communities([1.0, float("nan"), 0.0], 5)


def test_finish_run_handles_clock_skew_and_rich_json_stats(store, fixed_clock):
    run = store.start_run("communities")
    fixed_clock.advance(-timedelta(minutes=5))
    stats = {"counts": [1, 2, 3], "ratio": 0.25, "ok": True, "note": None, "nested": {"k": "v"}}
    finished = store.finish_run(run.run_id, stats)
    assert finished.finished_at == run.started_at
    assert finished.stats == stats
    assert store.list_gardener_runs("communities") == [finished]


def test_communities_gardener_runs_and_manifests_persist_across_reopen(tmp_path, fixed_clock):
    path = tmp_path / "runs_persist.duckdb"
    item = community(fixed_clock, level=0, member_ids=["ent_a", "ent_b"])
    run_manifest = manifest("run_persist", 3)

    with DuckDBStore(path, clock=fixed_clock, embed_model_id="m", embed_dim=3) as opened:
        opened.upsert_community(item)
        started = opened.start_run("merge")
        fixed_clock.advance(timedelta(minutes=2))
        finished = opened.finish_run(started.run_id, {"merged": 1, "ids": ["ent_a"]})
        opened.insert_run_manifest(run_manifest)

    with DuckDBStore(path, clock=fixed_clock, embed_model_id="m", embed_dim=3) as reopened:
        assert reopened.list_communities() == [item]
        assert [h.community for h in reopened.search_communities([1.0, 0.0, 0.0], 3)] == [item]
        assert reopened.list_gardener_runs("merge") == [finished]
        assert reopened.list_runs() == [run_manifest]
