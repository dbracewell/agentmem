"""S-022 acceptance checks written independently of the engineer's tests.

Each test names the acceptance criterion it covers.
"""

import logging
import threading
import time
from datetime import UTC, datetime, timedelta

import pytest

from agentmem.config import Settings
from agentmem.engine import MemoryEngine
from agentmem.extract.predicates import PredicateRegistry
from agentmem.gardener import jobs
from agentmem.gardener.jobs import CONTRADICTION_SWEEP, Job, JobContext, run_jobs
from agentmem.gardener.scheduler import Gardener
from agentmem.models import Chunk, Claim, Document, Entity, LinkKind, Provenance, TimePrecision
from agentmem.store.base import ClaimKey
from agentmem.store.duckdb_store import DuckDBStore

Y2021 = datetime(2021, 1, 1, tzinfo=UTC)
Y2023 = datetime(2023, 1, 1, tzinfo=UTC)


@pytest.fixture
def registry():
    """Put the job registry back the way it was, as ``register`` mutates a module global."""
    saved = dict(jobs._REGISTRY)
    yield
    jobs._REGISTRY.clear()
    jobs._REGISTRY.update(saved)


@pytest.fixture
def engine(fixed_clock, hashing_embedder):
    with MemoryEngine.open(
        Settings(db_path=":memory:"), clock=fixed_clock, embedder=hashing_embedder
    ) as opened:
        yield opened


@pytest.fixture
def store(fixed_clock):
    with DuckDBStore(":memory:", clock=fixed_clock, embed_model_id="m", embed_dim=3) as opened:
        yield opened


@pytest.fixture
def ctx(store, fixed_clock):
    settings = Settings(db_path=":memory:", gardener={"batch_size": 2})
    return JobContext(store, settings, PredicateRegistry.load())


def wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def add_claim(store, clock, subject_id, obj, valid_from, *, predicate="works_at"):
    clock.advance(timedelta(hours=1))
    now = clock.now()
    claim = Claim(
        subject_id=subject_id,
        predicate=predicate,
        object_literal=obj,
        object_norm=obj,
        valid_from=valid_from,
        valid_from_precision=TimePrecision.DAY,
        tx_from=now,
        confidence=0.6,
    )
    document = Document(
        source_id="src", path=claim.claim_id, content_hash=obj, mtime=now, tx_from=now
    )
    piece = Chunk(ord=0, text=obj, text_hash=obj, start_offset=0, end_offset=len(obj))
    chunk = store.put_document(document, [piece]).chunks[0]
    store.insert_claim(
        claim,
        [
            Provenance(
                claim_id=claim.claim_id,
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                extractor_model="fake",
                added_at=now,
            )
        ],
    )
    return claim.claim_id


# --- AC 1: one gardener_runs row per job, with stats ----------------------------------------


def test_one_row_per_registered_job_with_stats(engine, registry):
    jobs.register(Job("alpha", lambda ctx: {"a": 1}))
    jobs.register(Job("beta", lambda ctx: {"b": 2}))

    report = engine.run_gardener_once()

    assert [run.job for run in report.runs] == [
        CONTRADICTION_SWEEP,
        "dedup",
        "decay",
        "communities",
        "alpha",
        "beta",
    ]
    rows = {row.job: row for row in engine._store.list_gardener_runs()}
    assert sorted(rows) == sorted(
        ["alpha", "beta", "dedup", "decay", "communities", CONTRADICTION_SWEEP]
    )
    for run in report.runs:
        row = rows[run.job]
        assert row.run_id == run.run_id, "the report and the stored row are not the same run"
        assert row.started_at is not None and row.finished_at is not None
        assert row.error is None
        assert row.stats["seconds"] >= 0
    assert rows["alpha"].stats["a"] == 1
    assert rows["beta"].stats["b"] == 2


def test_named_jobs_run_once_each_in_order(engine, registry):
    jobs.register(Job("alpha", lambda ctx: {"a": 1}))

    report = engine.run_gardener_once([CONTRADICTION_SWEEP, "alpha", CONTRADICTION_SWEEP])

    assert [run.job for run in report.runs] == [CONTRADICTION_SWEEP, "alpha"]
    assert len(engine._store.list_gardener_runs()) == 2


def test_unknown_job_raises_before_any_row_is_written(engine):
    with pytest.raises(ValueError, match="nope"):
        engine.run_gardener_once(["nope", CONTRADICTION_SWEEP])
    assert engine._store.list_gardener_runs() == []


def test_contradiction_sweep_is_registered_first_and_resolves_a_real_contradiction(
    store, ctx, fixed_clock, registry
):
    now = fixed_clock.now()
    ada = store.add_entity(
        Entity(name="ada", norm_name="ada", type="thing", created_at=now, updated_at=now)
    )
    older = add_claim(store, fixed_clock, ada.entity_id, "acme", Y2021)
    add_claim(store, fixed_clock, ada.entity_id, "globex", Y2023)
    key = ClaimKey(ada.entity_id, "works_at")
    assert store.list_unconsolidated_keys() == [key]

    report = run_jobs(ctx, jobs.job_names())

    assert [run.job for run in report.runs] == [
        CONTRADICTION_SWEEP,
        "dedup",
        "decay",
        "communities",
    ]
    stats = report.runs[0].stats
    assert stats["keys"] == 1
    assert stats["superseded"] == 1
    assert stats["batches"] == 1
    # the sweep really resolved it: only the newer claim is current, and the store row agrees
    assert [c.object_literal for c in store.find_active(key)] == ["globex"]
    assert store.list_unconsolidated_keys() == []
    row = store.list_gardener_runs(CONTRADICTION_SWEEP)[0]
    assert (row.error, row.stats["superseded"], row.stats["keys"]) == (None, 1, 1)
    links = store.get_claim_links(older, kind=LinkKind.SUPERSEDED_BY)
    assert len(links) == 1


def test_sweep_batches_unconsolidated_keys_by_batch_size(store, ctx, fixed_clock, registry):
    keys = []
    for name in ("ada", "bob", "cyd", "dee", "eve"):
        now = fixed_clock.now()
        entity = store.add_entity(
            Entity(name=name, norm_name=name, type="thing", created_at=now, updated_at=now)
        )
        keys.append(ClaimKey(entity.entity_id, "works_at"))
        add_claim(store, fixed_clock, entity.entity_id, f"corp-{name}", Y2021)
    assert len(store.list_unconsolidated_keys()) == 5

    stats = run_jobs(ctx, [CONTRADICTION_SWEEP]).runs[0].stats

    assert stats["keys"] == 5
    assert stats["batches"] == 3, "batch_size is 2, so 5 keys need 3 batches"
    assert store.list_unconsolidated_keys() == []


# --- AC 2: a job that raises is logged and does not stop the others --------------------------


def test_failing_job_is_logged_persisted_and_others_still_run(engine, registry, caplog):
    def boom(ctx):
        raise ValueError("bad stats")

    jobs.register(Job("alpha", lambda ctx: {"a": 1}))
    jobs.register(Job("boom", boom))
    jobs.register(Job("zeta", lambda ctx: {"z": 9}))

    with caplog.at_level(logging.ERROR, logger="agentmem.gardener.jobs"):
        report = engine.run_gardener_once()

    assert [run.job for run in report.runs] == [
        CONTRADICTION_SWEEP,
        "dedup",
        "decay",
        "communities",
        "alpha",
        "boom",
        "zeta",
    ]
    rows = {row.job: row for row in engine._store.list_gardener_runs()}
    assert rows["boom"].error == "ValueError: bad stats"
    assert rows["boom"].finished_at is not None, "a failed run was left unfinished"
    assert rows["zeta"].error is None and rows["zeta"].stats["z"] == 9
    assert rows[CONTRADICTION_SWEEP].error is None
    assert "gardener job boom failed" in caplog.text


def test_stop_event_before_a_run_starts_leaves_nothing_to_run(store, ctx, registry):
    jobs.register(Job("alpha", lambda ctx: {"a": 1}))
    ctx.stop.set()

    assert run_jobs(ctx).runs == []
    assert store.list_gardener_runs() == []


# --- AC 3: the scheduler thread stops promptly, and survives failures ------------------------


def make_gardener(fixed_clock, *, ablation=None, **gardener):
    store = DuckDBStore(":memory:", clock=fixed_clock, embed_model_id="m", embed_dim=3)
    settings = Settings(
        db_path=":memory:",
        ablation=ablation or {},
        gardener={"interval_seconds": 50, "idle_seconds": 5, **gardener},
    )
    ctx = JobContext(store, settings, PredicateRegistry.load())
    return store, ctx, Gardener(ctx, clock=fixed_clock, poll_seconds=0.01)


def test_stop_event_stops_the_thread_promptly(fixed_clock):
    store, ctx, gardener = make_gardener(fixed_clock)
    gardener.start()
    assert gardener.running

    started = time.monotonic()
    ctx.stop.set()
    assert wait_for(lambda: not gardener.running, timeout=2.0), "the thread ignored the stop event"
    assert time.monotonic() - started < 2.0
    gardener.stop()
    assert not gardener.running
    store.close()


def test_stop_event_ends_a_batch_running_job_early(fixed_clock, registry):
    batches = []

    def long_job(ctx):
        while not ctx.stop.is_set():
            ctx.yield_between_batches()
            batches.append(1)
        return {"batches": len(batches)}

    jobs.register(Job("long_job", long_job))
    store, ctx, gardener = make_gardener(fixed_clock)
    gardener.start()
    try:
        fixed_clock.advance(timedelta(seconds=50))
        assert wait_for(lambda: batches), "the job never started"
        ctx.stop.set()
        assert wait_for(lambda: not gardener.running, timeout=2.0)
        rows = store.list_gardener_runs("long_job")
        assert len(rows) == 1 and rows[0].finished_at is not None
        assert rows[0].stats["batches"] == len(batches)
    finally:
        gardener.stop()
        store.close()


def test_thread_survives_a_failing_job_and_still_runs_the_others(fixed_clock, registry):
    def boom(ctx):
        raise RuntimeError("kaput")

    jobs.register(Job("boom", boom))
    store, ctx, gardener = make_gardener(fixed_clock)
    gardener.start()
    try:
        for tick in (1, 2):
            fixed_clock.advance(timedelta(seconds=50))
            assert wait_for(
                lambda want=tick: (
                    len([r for r in store.list_gardener_runs("boom") if r.error]) == want
                )
            ), f"tick {tick} did not log the failing job"
            assert wait_for(
                lambda want=tick: (
                    len([r for r in store.list_gardener_runs(CONTRADICTION_SWEEP) if r.finished_at])
                    == want
                )
            ), f"tick {tick} did not run the other job"
            assert gardener.running, "the scheduler thread stopped after a failing job"
        errors = {r.error for r in store.list_gardener_runs("boom")}
        assert errors == {"RuntimeError: kaput"}
    finally:
        gardener.stop()
        store.close()


def test_running_thread_does_not_run_when_gardener_is_disabled(fixed_clock):
    store, ctx, gardener = make_gardener(fixed_clock, ablation={"disable_gardener": True})
    gardener.start()
    fixed_clock.advance(timedelta(seconds=1000))
    time.sleep(0.05)
    assert not gardener.running
    assert store.list_gardener_runs() == []
    gardener.stop()
    store.close()


def test_no_threads_are_left_behind(fixed_clock, registry):
    names_before = {thread.name for thread in threading.enumerate()}
    store, ctx, gardener = make_gardener(fixed_clock)
    gardener.start()
    assert "gardener" in {thread.name for thread in threading.enumerate()}
    gardener.stop()
    assert not ({thread.name for thread in threading.enumerate()} & {"gardener"}) - names_before
    store.close()
