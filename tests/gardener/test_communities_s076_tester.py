"""S-076 tester checks for stale community deletion and clock injection.

These exercise real membership changes (not only synthetic stale rows) and verify that
``MemoryEngine`` passes its injected clock all the way through ``JobContext`` into
``communities.updated_at``.
"""

from datetime import timedelta

import pytest

from agentmem.config import Settings
from agentmem.embed.hashing import HashingEmbedder
from agentmem.engine import MemoryEngine
from agentmem.gardener import communities
from agentmem.gardener.jobs import COMMUNITIES
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.routing import ModelRouter, TaskClass
from agentmem.models import Chunk, Claim, ClaimStatus, Community, Document, Entity, Provenance
from agentmem.store.base import Store
from agentmem.store.duckdb_store import DuckDBStore

EMBEDDER = HashingEmbedder()


def _add_entity(store: Store, clock, name: str, *, entity_id: str | None = None) -> Entity:
    clock.advance(timedelta(seconds=1))
    now = clock.now()
    fields: dict = {
        "name": name,
        "norm_name": name.lower(),
        "type": "thing",
        "created_at": now,
        "updated_at": now,
    }
    if entity_id is not None:
        fields["entity_id"] = entity_id
    return store.add_entity(Entity(**fields))


def _link(store: Store, clock, subject: Entity, obj: Entity) -> Claim:
    clock.advance(timedelta(hours=1))
    now = clock.now()
    claim = Claim(
        subject_id=subject.entity_id,
        predicate="related_to",
        object_entity_id=obj.entity_id,
        object_norm=obj.norm_name,
        valid_from=now,
        tx_from=now,
        confidence=0.8,
    )
    doc = Document(source_id="src", path=claim.claim_id, content_hash="h", mtime=now, tx_from=now)
    piece = Chunk(ord=0, text="t", text_hash="t", start_offset=0, end_offset=1)
    chunk = store.put_document(doc, [piece]).chunks[0]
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
    return claim


@pytest.fixture
def store(fixed_clock):
    with DuckDBStore(
        ":memory:", clock=fixed_clock, embed_model_id=EMBEDDER.model_id, embed_dim=EMBEDDER.dim
    ) as opened:
        yield opened


def _two_clusters(store: Store, clock):
    """Two disconnected clusters with deterministic, ordered entity IDs."""
    b = _add_entity(store, clock, "beta", entity_id="ent_b")
    c = _add_entity(store, clock, "gamma", entity_id="ent_c")
    d = _add_entity(store, clock, "delta", entity_id="ent_d")
    e = _add_entity(store, clock, "epsilon", entity_id="ent_e")
    bc = _link(store, clock, b, c)
    de = _link(store, clock, d, e)
    return {"b": b, "c": c, "d": d, "e": e}, {"bc": bc, "de": de}


def test_vanished_community_after_entity_merge_is_deleted(store, fixed_clock):
    """Merging a two-node cluster into one canonical entity deletes its community row."""
    nodes, _ = _two_clusters(store, fixed_clock)
    first = communities.refresh(store, ScriptedLLM("bc", "de"), EMBEDDER, clock=fixed_clock)
    assert first.summarised == 2 and first.deleted == 0

    before = {tuple(c.member_ids): c.community_id for c in store.list_communities()}
    de_id = before[(nodes["d"].entity_id, nodes["e"].entity_id)]
    bc_id = before[(nodes["b"].entity_id, nodes["c"].entity_id)]

    store.set_canonical(nodes["e"].entity_id, nodes["d"].entity_id)

    llm = ScriptedLLM()
    second = communities.refresh(store, llm, EMBEDDER, clock=fixed_clock)
    assert second.deleted == 1 and second.unchanged == 1 and second.summarised == 0
    assert llm.calls == []
    remaining = store.list_communities()
    assert [c.community_id for c in remaining] == [bc_id]
    assert de_id not in {c.community_id for c in remaining}


def test_vanished_community_after_claim_retraction_is_deleted(store, fixed_clock):
    """Closing or retracting all links in a cluster deletes its community row."""
    nodes, claims = _two_clusters(store, fixed_clock)
    communities.refresh(store, ScriptedLLM("bc", "de"), EMBEDDER, clock=fixed_clock)

    store.revise_claim(claims["de"].version_id, {"status": ClaimStatus.RETRACTED})
    stats = communities.refresh(store, ScriptedLLM(), EMBEDDER, clock=fixed_clock)
    assert stats.deleted == 1 and stats.unchanged == 1
    assert [c.member_ids for c in store.list_communities()] == [
        [nodes["b"].entity_id, nodes["c"].entity_id]
    ]

    store.close_version(claims["bc"].version_id)
    final = communities.refresh(store, ScriptedLLM(), EMBEDDER, clock=fixed_clock)
    assert final.deleted == 1 and final.communities == 0 and final.summarised == 0
    assert store.list_communities() == []


def test_changed_smallest_member_after_joining_leaves_one_row(store, fixed_clock):
    """Adding a smaller entity ID to a cluster replaces the old key with exactly one row."""
    nodes, _ = _two_clusters(store, fixed_clock)
    communities.refresh(store, ScriptedLLM("bc", "de"), EMBEDDER, clock=fixed_clock)

    before = {tuple(c.member_ids): c.community_id for c in store.list_communities()}
    old_bc_id = before[(nodes["b"].entity_id, nodes["c"].entity_id)]
    de_id = before[(nodes["d"].entity_id, nodes["e"].entity_id)]

    # ent_a sorts before ent_b, so the cluster's community_id changes.
    a = _add_entity(store, fixed_clock, "alpha", entity_id="ent_a")
    _link(store, fixed_clock, a, nodes["b"])

    llm = ScriptedLLM("abc")
    stats = communities.refresh(store, llm, EMBEDDER, clock=fixed_clock)
    assert stats.deleted == 1 and stats.summarised == 1 and stats.unchanged == 1
    assert len(llm.calls) == 1

    stored = store.list_communities()
    assert len(stored) == 2
    assert old_bc_id not in {c.community_id for c in stored}
    abc_rows = [c for c in stored if nodes["b"].entity_id in c.member_ids]
    assert len(abc_rows) == 1
    assert abc_rows[0].member_ids == ["ent_a", "ent_b", "ent_c"]
    assert abc_rows[0].summary == "abc"
    assert any(c.community_id == de_id for c in stored)


def test_engine_clock_sets_community_updated_at(fixed_clock, hashing_embedder):
    """MemoryEngine propagates its injected clock into JobContext and communities.updated_at."""
    gardener_llm = ScriptedLLM("first bc", "first de", model_id="gardener-model")
    router = ModelRouter(
        small={
            TaskClass.EXTRACTION: ScriptedLLM(),
            TaskClass.GARDENER: gardener_llm,
            TaskClass.SYNTHESIS: ScriptedLLM(),
        }
    )
    with MemoryEngine.open(
        Settings(db_path=":memory:"), clock=fixed_clock, embedder=hashing_embedder, router=router
    ) as engine:
        nodes, _ = _two_clusters(engine._store, fixed_clock)
        fixed_clock.advance(timedelta(days=2))
        t1 = fixed_clock.now()

        report = engine.run_gardener_once([COMMUNITIES])
        assert report.runs[0].error is None
        assert report.runs[0].stats["summarised"] == 2
        assert {c.updated_at for c in engine._store.list_communities()} == {t1}

        # Advance the engine clock and change only the bc community.
        fixed_clock.advance(timedelta(days=5))
        _link(engine._store, fixed_clock, nodes["c"], nodes["b"])
        fixed_clock.advance(timedelta(hours=3))
        t2 = fixed_clock.now()
        gardener_llm.queue("updated bc")

        report2 = engine.run_gardener_once([COMMUNITIES])
        assert report2.runs[0].error is None
        assert report2.runs[0].stats["summarised"] == 1
        assert report2.runs[0].stats["unchanged"] == 1

        by_members = {tuple(c.member_ids): c for c in engine._store.list_communities()}
        assert by_members[(nodes["b"].entity_id, nodes["c"].entity_id)].updated_at == t2
        assert by_members[(nodes["d"].entity_id, nodes["e"].entity_id)].updated_at == t1


def test_refresh_does_not_delete_higher_level_communities(store, fixed_clock):
    """Level-0 refresh leaves higher-level community rows untouched."""
    _two_clusters(store, fixed_clock)
    higher = Community(
        community_id="com_level1",
        level=1,
        member_ids=["ent_b", "ent_c", "ent_d", "ent_e"],
        summary="top level",
        summary_model="fake",
        member_hash="h_top",
        embedding=None,
        updated_at=fixed_clock.now(),
    )
    store.upsert_community(higher)

    stats = communities.refresh(store, ScriptedLLM("bc", "de"), EMBEDDER, clock=fixed_clock)
    assert stats.deleted == 0 and stats.summarised == 2
    assert store.list_communities(level=1) == [higher]
