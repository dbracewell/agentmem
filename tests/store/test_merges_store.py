import inspect
import re
from datetime import timedelta
from pathlib import Path

import pytest

import agentmem
import agentmem.store.duckdb_store as duckdb_store
from agentmem.models import Claim, Entity, MergeRecord
from agentmem.names import normalize_name
from agentmem.store.base import Store, StoreError
from agentmem.store.duckdb_store import DuckDBStore


@pytest.fixture
def store(fixed_clock):
    with DuckDBStore(":memory:", clock=fixed_clock, embed_model_id="m", embed_dim=3) as opened:
        yield opened


@pytest.fixture
def add_entity(store, fixed_clock):
    def add(name):
        return store.add_entity(
            Entity(
                name=name,
                norm_name=normalize_name(name),
                type="person",
                created_at=fixed_clock.now(),
                updated_at=fixed_clock.now(),
            )
        )

    return add


def make_claim(subject, fixed_clock, obj="acme"):
    return Claim(
        subject_id=subject.entity_id,
        predicate="works_at",
        object_literal=obj,
        object_norm=obj,
        valid_from=fixed_clock.now(),
        tx_from=fixed_clock.now(),
        confidence=0.8,
    )


def merge_record(fixed_clock, winner, *losers, **extra):
    return MergeRecord(
        winner_id=winner.entity_id,
        loser_ids=[loser.entity_id for loser in losers],
        reason="same name",
        score=0.93,
        created_at=fixed_clock.now(),
        **extra,
    )


def test_merge_round_trip(store, add_entity, fixed_clock):
    a, b, c = add_entity("Ada"), add_entity("A. Lovelace"), add_entity("Ada L")
    record = merge_record(fixed_clock, a, b, c)
    store.insert_merge(record)
    assert store.get_merge(record.merge_id) == record
    assert store.get_merge("mrg_missing") is None
    with pytest.raises(StoreError):
        store.insert_merge(record)


def test_list_merges_newest_first_and_undo(store, add_entity, fixed_clock):
    a, b, c = add_entity("Ada"), add_entity("Bob"), add_entity("Cy")
    first = merge_record(fixed_clock, a, b)
    fixed_clock.advance(timedelta(hours=1))
    second = merge_record(fixed_clock, a, c)
    store.insert_merge(first)
    store.insert_merge(second)
    assert [m.merge_id for m in store.list_merges()] == [second.merge_id, first.merge_id]
    assert [m.merge_id for m in store.list_merges(limit=1)] == [second.merge_id]

    fixed_clock.advance(timedelta(hours=1))
    undone = store.mark_merge_undone(first.merge_id)
    assert undone.undone_at == fixed_clock.now()
    assert store.get_merge(first.merge_id) == undone
    assert [m.merge_id for m in store.list_merges(include_undone=False)] == [second.merge_id]
    assert len(store.list_merges()) == 2
    with pytest.raises(StoreError):
        store.mark_merge_undone(first.merge_id)
    with pytest.raises(StoreError):
        store.mark_merge_undone("mrg_missing")


def test_set_canonical_repoints_and_flattens(store, add_entity, fixed_clock):
    a, b, c, d = (add_entity(n) for n in ("Ada", "Bob", "Cy", "Di"))
    claim = make_claim(c, fixed_clock)
    store.insert_claim(claim)

    store.set_canonical(c.entity_id, b.entity_id)
    assert store.get_entity(c.entity_id).canonical_id == b.entity_id
    assert store.get_entity(c.entity_id).merged_into == b.entity_id

    # b (which has c merged into it) goes into a: c is flattened to a, not left pointing at b.
    fixed_clock.advance(timedelta(hours=1))
    changed = store.set_canonical(b.entity_id, a.entity_id)
    assert {e.entity_id for e in changed} == {b.entity_id, c.entity_id}
    assert store.get_entity(c.entity_id).canonical_id == a.entity_id
    assert store.get_entity(c.entity_id).merged_into == b.entity_id
    assert store.get_entity(b.entity_id).merged_into == a.entity_id
    assert store.get_entity(c.entity_id).updated_at == fixed_clock.now()
    assert {e.entity_id for e in store.list_entity_members(a.entity_id)} == {
        a.entity_id,
        b.entity_id,
        c.entity_id,
    }
    # Claims are untouched and are read through the canonical entity.
    assert store.claim_history(claim.claim_id) == [claim]
    assert [x.claim_id for x in store.query_current(a.entity_id)] == [claim.claim_id]

    # Merging into a member resolves to its canonical entity.
    store.set_canonical(d.entity_id, c.entity_id)
    assert store.get_entity(d.entity_id).canonical_id == a.entity_id


def test_set_canonical_undo_restores_one_entity(store, add_entity):
    a, b, c = add_entity("Ada"), add_entity("Bob"), add_entity("Cy")
    store.set_canonical(b.entity_id, a.entity_id)
    store.set_canonical(c.entity_id, a.entity_id)
    restored = store.set_canonical(b.entity_id, b.entity_id)
    assert [e.entity_id for e in restored] == [b.entity_id]
    assert store.get_entity(b.entity_id).canonical_id == b.entity_id
    assert store.get_entity(b.entity_id).merged_into is None
    assert store.get_entity(c.entity_id).canonical_id == a.entity_id
    assert store.set_canonical(b.entity_id, b.entity_id) == []


def test_set_canonical_rejects_cycles_and_unknown(store, add_entity):
    a, b = add_entity("Ada"), add_entity("Bob")
    store.set_canonical(b.entity_id, a.entity_id)
    with pytest.raises(StoreError):
        store.set_canonical(a.entity_id, b.entity_id)
    with pytest.raises(StoreError):
        store.set_canonical(a.entity_id, a.entity_id + "x")
    with pytest.raises(StoreError):
        store.set_canonical("ent_missing", a.entity_id)
    assert store.get_entity(a.entity_id).canonical_id == a.entity_id


def test_overwrite_claim_in_place_changes_content_only(store, add_entity, fixed_clock):
    ada = add_entity("Ada")
    claim = make_claim(ada, fixed_clock)
    store.insert_claim(claim)
    updated = store.overwrite_claim_in_place(
        claim.version_id, {"object_literal": "initech", "object_norm": "initech", "confidence": 0.5}
    )
    assert updated.object_norm == "initech"
    stored = store.claim_history(claim.claim_id)
    assert stored == [updated]
    assert stored[0].tx_from == claim.tx_from
    assert stored[0].tx_to is None


def test_overwrite_claim_in_place_rejects_bad_input(store, add_entity, fixed_clock):
    ada = add_entity("Ada")
    claim = make_claim(ada, fixed_clock)
    store.insert_claim(claim)
    for key in ("version_id", "claim_id", "tx_from", "tx_to"):
        with pytest.raises(StoreError):
            store.overwrite_claim_in_place(claim.version_id, {key: None})
    with pytest.raises(StoreError):
        store.overwrite_claim_in_place("ver_missing", {"confidence": 0.1})
    with pytest.raises(StoreError):
        store.overwrite_claim_in_place(claim.version_id, {"subject_id": "ent_missing"})
    assert store.claim_history(claim.claim_id) == [claim]


def test_other_writers_never_change_claim_content(store, add_entity, fixed_clock):
    ada, bob = add_entity("Ada"), add_entity("Bob")
    claim = make_claim(ada, fixed_clock)
    store.insert_claim(claim)
    fixed_clock.advance(timedelta(hours=1))
    revised = store.revise_claim(
        claim.version_id, {"object_norm": "initech", "object_literal": "x"}
    )
    store.mark_consolidated([revised.version_id])
    store.set_canonical(ada.entity_id, bob.entity_id)
    # The first version's content is as inserted; only tx_to moved.
    first = store.get_claim_version(claim.version_id)
    assert first == claim.model_copy(update={"tx_to": revised.tx_from})


def test_overwrite_is_the_only_claim_content_update_in_the_source():
    source = Path(duckdb_store.__file__).read_text()
    assert source.count("UPDATE claims") == 2
    assert "UPDATE claims SET tx_to = ? WHERE version_id = ?" in source
    start = source.index("def overwrite_claim_in_place")
    assert source.index("UPDATE claims SET {", start) > start


def test_new_store_methods_have_docstrings_and_matching_implementations():
    new_methods = (
        "insert_run_manifest",
        "list_runs",
        "start_run",
        "finish_run",
        "insert_merge",
        "get_merge",
        "list_merges",
        "mark_merge_undone",
        "set_canonical",
        "upsert_community",
        "list_communities",
        "search_communities",
        "overwrite_claim_in_place",
    )
    missing_docs = []
    for name in new_methods:
        protocol_method = getattr(Store, name, None)
        impl_method = getattr(DuckDBStore, name, None)
        assert protocol_method is not None, f"Store.{name} is missing"
        assert impl_method is not None, f"DuckDBStore.{name} is missing"
        assert inspect.signature(protocol_method) == inspect.signature(impl_method), (
            f"signature mismatch for {name}"
        )
        if not inspect.getdoc(protocol_method):
            missing_docs.append(name)
    assert missing_docs == [], f"Store methods missing docstrings: {missing_docs}"

    overwrite_doc = inspect.getdoc(Store.overwrite_claim_in_place) or ""
    assert "ablation" in overwrite_doc.lower()
    assert "--overwrite-only" in overwrite_doc


def test_set_canonical_noop_undo_does_not_mutate_row(store, add_entity, fixed_clock):
    ada = add_entity("Ada")
    fixed_clock.advance(timedelta(hours=2))
    assert store.set_canonical(ada.entity_id, ada.entity_id) == []
    assert store.get_entity(ada.entity_id) == ada


def test_list_merges_limit_and_pre_undone_record(store, add_entity, fixed_clock):
    a, b, c = add_entity("Ada"), add_entity("Bob"), add_entity("Cy")
    active = merge_record(fixed_clock, a, b)
    fixed_clock.advance(timedelta(minutes=1))
    pre_undone = merge_record(fixed_clock, a, c, undone_at=fixed_clock.now())
    store.insert_merge(active)
    store.insert_merge(pre_undone)

    assert store.list_merges(limit=0) == []
    assert [m.merge_id for m in store.list_merges(include_undone=False)] == [active.merge_id]
    with pytest.raises(ValueError, match="negative"):
        store.list_merges(limit=-1)
    with pytest.raises(StoreError):
        store.mark_merge_undone(pre_undone.merge_id)


def test_overwrite_claim_in_place_validation_and_object_entity(store, add_entity, fixed_clock):
    ada, acme = add_entity("Ada"), add_entity("Acme")
    claim = make_claim(ada, fixed_clock)
    store.insert_claim(claim)

    with pytest.raises(StoreError):
        store.overwrite_claim_in_place(claim.version_id, {"object_entity_id": "ent_missing"})
    with pytest.raises(ValueError):
        store.overwrite_claim_in_place(claim.version_id, {"confidence": 1.5})
    with pytest.raises(ValueError):
        store.overwrite_claim_in_place(
            claim.version_id, {"valid_to": fixed_clock.now() - timedelta(hours=1)}
        )
    assert store.claim_history(claim.claim_id) == [claim]

    updated = store.overwrite_claim_in_place(
        claim.version_id,
        {"object_entity_id": acme.entity_id, "object_literal": None, "object_norm": "acme"},
    )
    assert updated.object_entity_id == acme.entity_id
    assert store.claim_history(claim.claim_id) == [updated]


def test_no_other_source_file_updates_claims_table():
    package_root = Path(agentmem.__file__).parent
    duckdb_path = Path(duckdb_store.__file__).resolve()
    pattern = re.compile(r"\bupdate\s+claims\b", re.IGNORECASE)
    for path in sorted(package_root.rglob("*.py")):
        matches = pattern.findall(path.read_text())
        if path.resolve() == duckdb_path:
            assert len(matches) == 2
        else:
            assert matches == [], f"unexpected UPDATE claims in {path}"
