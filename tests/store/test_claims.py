from datetime import timedelta

import pytest

from agentmem.models import (
    AliasSource,
    Chunk,
    Claim,
    ClaimLink,
    ClaimStatus,
    Document,
    Entity,
    EntityAlias,
    LinkKind,
    Provenance,
)
from agentmem.names import normalize_name
from agentmem.store.base import ClaimKey, StoreError
from agentmem.store.duckdb_store import DuckDBStore

HOUR = timedelta(hours=1)


@pytest.fixture
def store(fixed_clock):
    with DuckDBStore(":memory:", clock=fixed_clock, embed_model_id="m", embed_dim=3) as opened:
        yield opened


@pytest.fixture
def add_entity(store, fixed_clock):
    def add(name, **extra):
        return store.add_entity(
            Entity(
                name=name,
                norm_name=normalize_name(name),
                type=extra.pop("type", "person"),
                created_at=fixed_clock.now(),
                updated_at=fixed_clock.now(),
                **extra,
            )
        )

    return add


@pytest.fixture
def make_claim(fixed_clock):
    def make(subject, predicate="works_at", obj="acme", **extra):
        return Claim(
            subject_id=subject.entity_id,
            predicate=predicate,
            object_literal=obj,
            object_norm=obj,
            valid_from=extra.pop("valid_from", fixed_clock.now()),
            tx_from=fixed_clock.now(),
            confidence=0.8,
            **extra,
        )

    return make


@pytest.fixture
def add_document(store, fixed_clock):
    def add(path="a.md", text="Ada works at Acme"):
        document = Document(
            source_id="src_1",
            path=path,
            content_hash=text,
            mtime=fixed_clock.now(),
            tx_from=fixed_clock.now(),
        )
        piece = Chunk(ord=0, text=text, text_hash=text, start_offset=0, end_offset=len(text))
        return store.put_document(document, [piece]).chunks[0]

    return add


def provenance(claim, chunk, clock, **extra):
    return Provenance(
        claim_id=claim.claim_id,
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        extractor_model="test",
        added_at=clock.now(),
        **extra,
    )


def test_entities_are_read_through_canonical_id(store, add_entity):
    ada = add_entity("Ada Lovelace", embedding=[1.0, 0.0, 0.0])
    countess = add_entity("Countess", canonical_id=ada.entity_id)
    chained = add_entity("A. L.", canonical_id=countess.entity_id)

    assert store.get_entity(ada.entity_id) == ada
    assert chained.canonical_id == ada.entity_id
    assert store.get_entity(countess.entity_id) == countess
    assert store.get_canonical_entity(countess.entity_id) == ada
    assert store.list_entity_members(chained.entity_id) == sorted(
        [ada, countess, chained], key=lambda entity: entity.entity_id
    )
    assert store.get_entity("ent_missing") is None
    assert store.get_canonical_entity("ent_missing") is None
    with pytest.raises(StoreError):
        add_entity("Nobody", canonical_id="ent_missing")
    with pytest.raises(StoreError):
        add_entity("Wrong size", embedding=[1.0])


def test_names_and_aliases_match_by_normalized_form(store, fixed_clock, add_entity):
    ada = add_entity("Ada Lovelace")
    countess = add_entity("Countess of Lovelace", canonical_id=ada.entity_id)
    alias = EntityAlias(
        entity_id=countess.entity_id,
        alias="Augusta  ADA King",
        norm_alias="Augusta  ADA King",
        source=AliasSource.MERGE,
        added_at=fixed_clock.now(),
    )
    store.add_alias(alias)
    store.add_alias(alias.model_copy(update={"alias": "augusta ada king"}))

    assert store.find_entities("  ada   LOVELACE ") == [ada]
    assert store.find_entities("augusta ada king") == [ada]
    assert store.find_entities("countess of lovelace") == [ada]
    assert store.find_entities("augusta ada king", type="project") == []
    assert store.find_entities("augusta") == []
    stored = alias.model_copy(update={"norm_alias": "augusta ada king"})
    assert store.list_aliases(ada.entity_id) == [stored]
    with pytest.raises(StoreError):
        store.add_alias(alias.model_copy(update={"entity_id": "ent_missing"}))


def test_a_change_closes_the_old_row_and_inserts_a_new_one(
    store, fixed_clock, add_entity, make_claim
):
    claim = make_claim(add_entity("Ada"))
    store.insert_claim(claim)
    changed_at = fixed_clock.advance(HOUR)

    revised = store.revise_claim(
        claim.version_id, {"status": ClaimStatus.SUPERSEDED, "valid_to": changed_at}
    )

    old, new = store.claim_history(claim.claim_id)
    assert old == claim.model_copy(update={"tx_to": changed_at})
    assert new == revised == store.get_claim(claim.claim_id)
    assert new.claim_id == claim.claim_id and new.version_id != claim.version_id
    assert (new.tx_from, new.tx_to) == (changed_at, None)
    assert new.status is ClaimStatus.SUPERSEDED and new.valid_to == changed_at


def test_invalid_changes_leave_the_claim_untouched(store, fixed_clock, add_entity, make_claim):
    claim = make_claim(add_entity("Ada"))
    store.insert_claim(claim)
    fixed_clock.advance(HOUR)

    with pytest.raises(StoreError):
        store.insert_claim(claim.model_copy(update={"version_id": "ver_other"}))
    with pytest.raises(StoreError):
        store.revise_claim(claim.version_id, {"claim_id": "clm_other"})
    with pytest.raises(StoreError):
        store.revise_claim(claim.version_id, {"subject_id": "ent_missing"})
    with pytest.raises(ValueError):
        store.revise_claim(claim.version_id, {"confidence": 2.0})

    assert store.claim_history(claim.claim_id) == [claim]


def test_close_version_only_closes_current_versions(store, fixed_clock, add_entity, make_claim):
    claim = make_claim(add_entity("Ada"))
    store.insert_claim(claim)
    closed_at = fixed_clock.advance(HOUR)

    assert store.close_version(claim.version_id) == claim.model_copy(update={"tx_to": closed_at})

    assert store.get_claim(claim.claim_id) is None
    with pytest.raises(StoreError):
        store.close_version(claim.version_id)
    with pytest.raises(StoreError):
        store.revise_claim(claim.version_id, {"confidence": 0.1})


def test_claim_lookups_cover_all_entities_sharing_a_canonical_id(
    store, fixed_clock, add_entity, make_claim
):
    ada = add_entity("Ada")
    countess = add_entity("Countess", canonical_id=ada.entity_id)
    other = add_entity("Other")
    first = make_claim(ada, valid_from=fixed_clock.now() - HOUR)
    second = make_claim(countess, obj="engine co")
    ended = make_claim(countess, obj="old co", valid_to=fixed_clock.now() + HOUR)
    archived = make_claim(ada, obj="archived co", status=ClaimStatus.ARCHIVED)
    hobby = make_claim(countess, predicate="likes", obj="maths")
    for claim in (first, second, ended, archived, hobby, make_claim(other)):
        store.insert_claim(claim)

    for entity in (ada, countess):
        key = ClaimKey(entity.entity_id, "works_at")
        assert store.find_active(key) == [first, second]
        listed = store.list_claims(entity.entity_id)
        assert {c.claim_id for c in listed} == {
            c.claim_id for c in (first, second, ended, archived, hobby)
        }
    assert store.list_claims(ada.entity_id, predicate="likes") == [hobby]
    assert store.find_active(ClaimKey("ent_missing", "works_at")) == []

    fixed_clock.advance(HOUR)
    revised = store.revise_claim(hobby.version_id, {"confidence": 0.5})
    assert store.list_claims(ada.entity_id, predicate="likes") == [revised]
    history = store.list_claims(ada.entity_id, predicate="likes", include_history=True)
    assert [c.version_id for c in history] == [hobby.version_id, revised.version_id]


def test_unconsolidated_keys_and_marking(store, fixed_clock, add_entity, make_claim):
    ada = add_entity("Ada")
    countess = add_entity("Countess", canonical_id=ada.entity_id)
    first = make_claim(ada)
    store.insert_claim(first)
    fixed_clock.advance(HOUR)
    second = make_claim(countess, obj="engine co")
    hobby = make_claim(countess, predicate="likes", obj="maths")
    store.insert_claim(second)
    store.insert_claim(hobby)
    works = ClaimKey(ada.entity_id, "works_at")
    likes = ClaimKey(ada.entity_id, "likes")
    assert store.list_unconsolidated_keys() == [works, likes]
    assert store.list_unconsolidated_keys(limit=1) == [works]
    marked_at = fixed_clock.advance(HOUR)

    marked = store.mark_consolidated([first.version_id, second.version_id])

    assert [c.claim_id for c in marked] == [first.claim_id, second.claim_id]
    assert all(c.consolidated for c in marked)
    old, new = store.claim_history(first.claim_id)
    assert old == first.model_copy(update={"tx_to": marked_at})
    assert new.consolidated
    assert store.list_unconsolidated_keys() == [likes]
    # Stale and already consolidated versions are left alone.
    assert store.mark_consolidated([first.version_id, new.version_id]) == []
    # A later change needs consolidating again.
    store.revise_claim(new.version_id, {"confidence": 0.9})
    assert works in store.list_unconsolidated_keys()


def test_claims_trace_to_chunks_and_documents(
    store, fixed_clock, add_entity, make_claim, add_document
):
    chunk = add_document()
    claim = make_claim(add_entity("Ada"))
    record = provenance(claim, chunk, fixed_clock, start_offset=0, end_offset=3, quote="Ada")

    store.insert_claim(claim, [record])
    store.add_provenance(record)

    assert store.get_provenance(claim.claim_id) == [record]
    assert store.get_chunk_provenance(chunk.chunk_id) == [record]
    assert store.get_chunk(record.chunk_id) == chunk
    assert store.get_document(record.doc_id).path == "a.md"


def test_provenance_must_point_at_stored_rows(
    store, fixed_clock, add_entity, make_claim, add_document
):
    chunk = add_document()
    claim = make_claim(add_entity("Ada"))
    good = provenance(claim, chunk, fixed_clock)

    with pytest.raises(StoreError):
        store.add_provenance(good)  # no such claim yet
    with pytest.raises(StoreError):
        store.insert_claim(claim, [good.model_copy(update={"doc_id": "doc_other"})])

    assert store.claim_history(claim.claim_id) == []


def test_claims_without_live_provenance_are_listed_for_retraction(
    store, fixed_clock, add_entity, make_claim, add_document
):
    first = add_document("a.md", "one")
    second = add_document("b.md", "two")
    ada = add_entity("Ada")
    lost = make_claim(ada, obj="lost")
    kept = make_claim(ada, obj="kept")
    store.insert_claim(lost, [provenance(lost, first, fixed_clock)])
    store.insert_claim(
        kept, [provenance(kept, first, fixed_clock), provenance(kept, second, fixed_clock)]
    )
    assert store.list_unsupported_claims() == []

    assert store.retire_provenance(first.doc_id) == sorted([lost.claim_id, kept.claim_id])

    assert store.list_unsupported_claims() == [lost]
    assert store.get_provenance(lost.claim_id, live_only=True) == []
    assert [p.live for p in store.get_provenance(lost.claim_id)] == [False]
    assert store.retire_provenance(first.doc_id) == []
    fixed_clock.advance(HOUR)
    store.revise_claim(lost.version_id, {"status": ClaimStatus.RETRACTED})
    assert store.list_unsupported_claims() == []


def test_claim_links(store, fixed_clock, add_entity, make_claim):
    ada = add_entity("Ada")
    old, new = make_claim(ada, obj="old"), make_claim(ada, obj="new")
    store.insert_claim(old)
    store.insert_claim(new)
    link = ClaimLink(
        from_claim_id=old.claim_id,
        to_claim_id=new.claim_id,
        kind=LinkKind.SUPERSEDED_BY,
        tx_from=fixed_clock.now(),
    )

    store.add_claim_link(link)
    store.add_claim_link(link)

    assert store.get_claim_links(old.claim_id) == [link]
    assert store.get_claim_links(new.claim_id, kind=LinkKind.SUPERSEDED_BY) == [link]
    assert store.get_claim_links(new.claim_id, kind=LinkKind.CORROBORATED_BY) == []
    with pytest.raises(StoreError):
        store.add_claim_link(link.model_copy(update={"to_claim_id": "clm_missing"}))
