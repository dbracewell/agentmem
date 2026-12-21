import threading
from datetime import timedelta

import pytest

from agentmem.config import Settings
from agentmem.embed.hashing import HashingEmbedder
from agentmem.extract.predicates import PredicateRegistry
from agentmem.gardener import communities
from agentmem.gardener.jobs import COMMUNITIES, JobContext, job_names, run_jobs
from agentmem.llm.base import LLMError
from agentmem.llm.fake import ScriptedLLM
from agentmem.models import Chunk, Claim, Document, Entity, Provenance
from agentmem.store.duckdb_store import DuckDBStore

EMBEDDER = HashingEmbedder()


@pytest.fixture
def store(fixed_clock):
    with DuckDBStore(
        ":memory:", clock=fixed_clock, embed_model_id=EMBEDDER.model_id, embed_dim=EMBEDDER.dim
    ) as opened:
        yield opened


@pytest.fixture
def add_entity(store, fixed_clock):
    def add(name):
        fixed_clock.advance(timedelta(seconds=1))
        now = fixed_clock.now()
        return store.add_entity(
            Entity(name=name, norm_name=name.lower(), type="thing", created_at=now, updated_at=now)
        )

    return add


@pytest.fixture
def link(store, fixed_clock):
    def add(subject, obj, predicate="related_to"):
        fixed_clock.advance(timedelta(hours=1))
        now = fixed_clock.now()
        claim = Claim(
            subject_id=subject.entity_id,
            predicate=predicate,
            object_entity_id=obj.entity_id,
            object_norm=obj.norm_name,
            valid_from=now,
            tx_from=now,
            confidence=0.8,
        )
        doc = Document(
            source_id="src", path=claim.claim_id, content_hash="h", mtime=now, tx_from=now
        )
        piece = Chunk(ord=0, text="t", text_hash="t", start_offset=0, end_offset=1)
        chunk = store.put_document(doc, [piece]).chunks[0]
        prov = Provenance(
            claim_id=claim.claim_id,
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            extractor_model="fake",
            added_at=now,
        )
        store.insert_claim(claim, [prov])

    return add


@pytest.fixture
def graph(add_entity, link):
    """Two disconnected clusters: a-b-c and d-e-f."""
    a, b, c, d, e, f = (add_entity(n) for n in "abcdef")
    link(a, b)
    link(b, c)
    link(d, e)
    link(e, f)
    return a, b, c, d, e, f


def refresh(store, llm):
    return communities.refresh(store, llm, EMBEDDER)


def test_two_clusters_yield_two_summarised_communities(store, graph):
    llm = ScriptedLLM("About a b c.", "About d e f.")
    stats = refresh(store, llm)
    assert stats.summarised == 2 and stats.failed == 0
    stored = store.list_communities()
    assert len(stored) == 2
    assert sorted(len(c.member_ids) for c in stored) == [3, 3]
    assert {c.summary for c in stored} == {"About a b c.", "About d e f."}
    assert all(c.embedding is not None and c.summary_model == "scripted" for c in stored)


def test_second_run_without_change_makes_no_llm_calls(store, graph):
    llm = ScriptedLLM("one", "two")
    refresh(store, llm)
    calls = len(llm.calls)
    stats = refresh(store, llm)
    assert len(llm.calls) == calls
    assert stats.unchanged == 2 and stats.summarised == 0


def test_new_claim_resummarises_only_its_community(store, graph, link):
    llm = ScriptedLLM("one", "two")
    refresh(store, llm)
    a, _, c, *_ = graph
    link(a, c)
    llm.queue("updated")
    stats = refresh(store, llm)
    assert len(llm.calls) == 3 and stats.summarised == 1 and stats.unchanged == 1
    assert "updated" in {c.summary for c in store.list_communities()}


def test_detection_is_deterministic(store, graph):
    first = [(d.community_id, d.member_ids, d.member_hash) for d in communities.detect(store)]
    second = [(d.community_id, d.member_ids, d.member_hash) for d in communities.detect(store)]
    assert first == second and len(first) == 2


def test_llm_failure_is_isolated(store, graph):
    llm = ScriptedLLM(LLMError("boom"), "fine")
    stats = refresh(store, llm)
    assert stats.failed == 1 and stats.summarised == 1
    assert len(store.list_communities()) == 1
    llm.queue("retry")
    stats = refresh(store, llm)  # the failed one is retried, the stored one is not
    assert stats.summarised == 1 and stats.unchanged == 1
    assert len(store.list_communities()) == 2


def test_job_is_registered_and_runs_through_run_jobs(store, graph):
    assert COMMUNITIES in job_names()
    ctx = JobContext(
        store,
        Settings.model_validate({}),
        PredicateRegistry.load(),
        llm=ScriptedLLM("x", "y"),
        embedder=EMBEDDER,
    )
    run = run_jobs(ctx, [COMMUNITIES]).runs[0]
    assert run.error is None and run.stats["summarised"] == 2


def test_job_without_model_is_skipped(store, graph):
    ctx = JobContext(store, Settings.model_validate({}), PredicateRegistry.load())
    run = run_jobs(ctx, [COMMUNITIES]).runs[0]
    assert run.error is None and run.stats["skipped"] == 1
    assert store.list_communities() == []


def _stale_copy(store, community_id):
    old = store.list_communities()[0]
    store.upsert_community(old.model_copy(update={"community_id": community_id}))
    return old


def test_row_for_a_vanished_community_is_deleted(store, graph):
    refresh(store, ScriptedLLM("one", "two"))
    _stale_copy(store, "com_vanished")
    stats = refresh(store, ScriptedLLM())
    assert stats.deleted == 1 and stats.unchanged == 2
    assert "com_vanished" not in {c.community_id for c in store.list_communities()}
    assert len(store.list_communities()) == 2


def test_changed_smallest_member_leaves_exactly_one_row(store, graph):
    refresh(store, ScriptedLLM("one", "two"))
    old = _stale_copy(store, "com_oldkey")  # same members under the previous key
    refresh(store, ScriptedLLM())
    rows = [c for c in store.list_communities() if c.member_ids == old.member_ids]
    assert [c.community_id for c in rows] == [old.community_id]


def test_stopped_refresh_deletes_nothing(store, graph):
    refresh(store, ScriptedLLM("one", "two"))
    _stale_copy(store, "com_vanished")
    stop = threading.Event()
    stop.set()
    communities.refresh(store, ScriptedLLM(), EMBEDDER, stop=stop)
    assert len(store.list_communities()) == 3


def test_updated_at_uses_the_injected_clock(store, graph, fixed_clock):
    ctx = JobContext(
        store,
        Settings.model_validate({}),
        PredicateRegistry.load(),
        clock=fixed_clock,
        llm=ScriptedLLM("x", "y"),
        embedder=EMBEDDER,
    )
    run_jobs(ctx, [COMMUNITIES])
    assert {c.updated_at for c in store.list_communities()} == {fixed_clock.now()}
