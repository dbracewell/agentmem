import threading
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
    TimePrecision,
)
from agentmem.names import normalize_name
from agentmem.store.base import ClaimKey, EntityName, StoreError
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


def test_normalize_name_unicode_and_idempotency():
    pairs = [
        ("  Ada\t\n  LOVELACE  ", "ada lovelace"),
        ("ﬁnch", "FINCH"),
        ("Ａｄａ", "ada"),
        ("Straße", "STRASSE"),
        ("Café", "CAFE\u0301"),
        ("\u0130stanbul", "i\u0307stanbul"),
        ("   ", ""),
    ]
    for left, right in pairs:
        norm_left = normalize_name(left)
        assert norm_left == normalize_name(right)
        assert normalize_name(norm_left) == norm_left


def test_aliases_match_unicode_normalized_form_and_deduplicate_canonical(
    store, fixed_clock, add_entity
):
    ada = store.add_entity(
        Entity(
            name="  Café  Straße  ",
            norm_name="  Café  Straße  ",
            type="person",
            created_at=fixed_clock.now(),
            updated_at=fixed_clock.now(),
        )
    )
    member = add_entity("Other Name", canonical_id=ada.entity_id)
    assert ada.norm_name == "café strasse"

    alias_a = EntityAlias(
        entity_id=ada.entity_id,
        alias="ﬁnch",
        norm_alias="ﬁnch",
        source=AliasSource.EXTRACTED,
        added_at=fixed_clock.now(),
    )
    alias_b = EntityAlias(
        entity_id=member.entity_id,
        alias="  FINCH\t",
        norm_alias="  FINCH\t",
        source=AliasSource.MERGE,
        added_at=fixed_clock.now(),
    )
    store.add_alias(alias_a)
    store.add_alias(alias_b)
    # Same normalized alias on the same entity is ignored, even with different unicode spelling.
    store.add_alias(
        EntityAlias(
            entity_id=ada.entity_id,
            alias="FINCH",
            norm_alias="FINCH",
            source=AliasSource.MERGE,
            added_at=fixed_clock.now(),
        )
    )

    assert store.find_entities("CAFE\u0301\nSTRASSE") == [ada]
    assert store.find_entities("ＦＩＮＣＨ") == [ada]
    assert len(store.list_aliases(ada.entity_id)) == 2
    assert store.list_aliases(member.entity_id) == store.list_aliases(ada.entity_id)
    assert store.list_aliases("ent_missing") == []
    assert store.list_entity_members("ent_missing") == []

    with pytest.raises(StoreError):
        store.add_entity(ada)


def test_multi_step_claim_revisions_keep_every_old_column_immutable(
    store, fixed_clock, add_entity
):
    ada = add_entity("Ada")
    acme = add_entity("Acme", type="org")
    engine_co = add_entity("Engine Co", type="org")

    t0 = fixed_clock.now()
    v1 = Claim(
        subject_id=ada.entity_id,
        predicate="works_at",
        object_entity_id=acme.entity_id,
        object_norm="acme",
        valid_from=t0,
        valid_from_precision=TimePrecision.DAY,
        tx_from=t0,
        confidence=0.6,
        ref_count=1,
        needs_review=False,
        cause="initial",
    )
    store.insert_claim(v1)

    t1 = fixed_clock.advance(HOUR)
    v2 = store.revise_claim(
        v1.version_id,
        {
            "confidence": 0.9,
            "ref_count": 2,
            "last_referenced_at": t1,
            "needs_review": True,
            "object_entity_id": engine_co.entity_id,
            "object_norm": "engine co",
            "cause": "corroboration",
        },
    )

    t2 = fixed_clock.advance(HOUR)
    v3 = store.revise_claim(
        v2.version_id,
        {"status": ClaimStatus.SUPERSEDED, "valid_to": t2, "cause": "contradiction:clm_2"},
    )

    h1, h2, h3 = store.claim_history(v1.claim_id)
    assert h1 == v1.model_copy(update={"tx_to": t1})
    assert h2 == v2.model_copy(update={"tx_to": t2})
    assert h3 == v3 == store.get_claim(v1.claim_id)
    assert {h1.claim_id, h2.claim_id, h3.claim_id} == {v1.claim_id}
    assert len({h1.version_id, h2.version_id, h3.version_id}) == 3
    assert store.get_claim_version(v1.version_id) == h1
    assert store.get_claim_version("ver_missing") is None
    assert store.get_claim("clm_missing") is None


def test_close_version_and_insert_claim_edge_cases(store, fixed_clock, add_entity, make_claim):
    ada = add_entity("Ada")
    t0 = fixed_clock.now()
    closed_input = make_claim(ada, tx_to=t0)
    with pytest.raises(StoreError, match="open"):
        store.insert_claim(closed_input)

    missing_obj = Claim(
        subject_id=ada.entity_id,
        predicate="works_at",
        object_entity_id="ent_missing",
        object_norm="missing",
        valid_from=t0,
        tx_from=t0,
        confidence=0.8,
    )
    with pytest.raises(StoreError, match="unknown entity"):
        store.insert_claim(missing_obj)

    v1 = make_claim(ada)
    store.insert_claim(v1)

    # Cannot close or revise before tx_from.
    fixed_clock.advance(-HOUR)
    with pytest.raises(StoreError, match="before"):
        store.close_version(v1.version_id)
    with pytest.raises(StoreError, match="before"):
        store.revise_claim(v1.version_id, {"confidence": 0.5})
    assert store.claim_history(v1.claim_id) == [v1]

    # Forbidden revision fields and invalid values roll back without modifying v1.
    t1 = fixed_clock.advance(2 * HOUR)
    for field, value in [
        ("version_id", "ver_x"),
        ("claim_id", "clm_x"),
        ("tx_from", t1),
        ("tx_to", t1),
    ]:
        with pytest.raises(StoreError):
            store.revise_claim(v1.version_id, {field: value})
    with pytest.raises(StoreError):
        store.revise_claim(v1.version_id, {"object_entity_id": "ent_missing"})
    with pytest.raises(ValueError):
        store.revise_claim(v1.version_id, {"valid_to": t0 - HOUR})
    with pytest.raises(ValueError):
        store.revise_claim(v1.version_id, {"unknown_field": 1})
    assert store.claim_history(v1.claim_id) == [v1]

    # Manual two-step close_version + insert_claim: overlap rejected, contiguous accepted.
    closed = store.close_version(v1.version_id)
    assert closed.tx_to == t1
    overlapping = Claim(
        claim_id=v1.claim_id,
        subject_id=ada.entity_id,
        predicate="works_at",
        object_literal="new",
        object_norm="new",
        valid_from=t0,
        tx_from=t0,
        confidence=0.9,
    )
    with pytest.raises(StoreError, match="overlap"):
        store.insert_claim(overlapping)

    successor = overlapping.model_copy(update={"tx_from": t1})
    store.insert_claim(successor)
    assert store.claim_history(v1.claim_id) == [closed, successor]


def test_find_active_and_list_claims_across_three_merged_entities_and_revisions(
    store, fixed_clock, add_entity, make_claim
):
    ada = add_entity("Ada")
    countess = add_entity("Countess", canonical_id=ada.entity_id)
    chained = add_entity("A. L.", canonical_id=countess.entity_id)

    c1 = make_claim(ada, valid_from=fixed_clock.now() - 2 * HOUR, obj="one")
    c2 = make_claim(countess, valid_from=fixed_clock.now() - HOUR, obj="two")
    c3 = make_claim(chained, valid_from=fixed_clock.now(), obj="three")
    superseded = make_claim(chained, obj="old", status=ClaimStatus.SUPERSEDED)
    retracted = make_claim(ada, obj="gone", status=ClaimStatus.RETRACTED)
    for claim in (c1, c2, c3, superseded, retracted):
        store.insert_claim(claim)

    for member in (ada, countess, chained):
        assert store.find_active(ClaimKey(member.entity_id, "works_at")) == [c1, c2, c3]
        listed = store.list_claims(member.entity_id)
        assert {c.claim_id for c in listed} == {
            c.claim_id for c in (c1, c2, c3, superseded, retracted)
        }

    # Revising an active claim keeps only the new current version in find_active.
    fixed_clock.advance(HOUR)
    c2_v2 = store.revise_claim(c2.version_id, {"confidence": 0.95})
    assert store.find_active(ClaimKey(chained.entity_id, "works_at")) == [c1, c2_v2, c3]

    # Superseding removes it from find_active across every member id.
    fixed_clock.advance(HOUR)
    store.revise_claim(c2_v2.version_id, {"status": ClaimStatus.SUPERSEDED})
    for member in (ada, countess, chained):
        assert store.find_active(ClaimKey(member.entity_id, "works_at")) == [c1, c3]


def test_unconsolidated_edge_cases(store, fixed_clock, add_entity, make_claim):
    ada = add_entity("Ada")
    already = make_claim(ada, predicate="known", consolidated=True)
    pending = make_claim(ada, predicate="pending")
    store.insert_claim(already)
    store.insert_claim(pending)

    assert store.list_unconsolidated_keys() == [ClaimKey(ada.entity_id, "pending")]
    assert store.list_unconsolidated_keys(limit=0) == []
    with pytest.raises(ValueError, match="negative"):
        store.list_unconsolidated_keys(limit=-1)

    fixed_clock.advance(HOUR)
    marked = store.mark_consolidated([pending.version_id, pending.version_id, "ver_missing"])
    assert len(marked) == 1
    assert marked[0].claim_id == pending.claim_id and marked[0].consolidated
    assert store.list_unconsolidated_keys() == []
    assert store.mark_consolidated([]) == []


def test_provenance_traces_across_document_and_claim_versions(
    store, fixed_clock, add_entity, make_claim, add_document
):
    chunk_v1 = add_document("notes.md", "Ada works at Acme")
    ada = add_entity("Ada")
    claim = make_claim(ada)
    span_a = provenance(claim, chunk_v1, fixed_clock, start_offset=0, end_offset=3, quote="Ada")
    span_b = provenance(claim, chunk_v1, fixed_clock, start_offset=13, end_offset=17, quote="Acme")
    no_span = provenance(claim, chunk_v1, fixed_clock)

    store.insert_claim(claim, [span_a, span_b, no_span])
    # Identical live provenance with NULL offsets is not duplicated.
    store.add_provenance(no_span)
    assert len(store.get_provenance(claim.claim_id)) == 3

    # Update the document (closing v1) and revise the claim: provenance still traces to v1.
    fixed_clock.advance(HOUR)
    add_document("notes.md", "Ada retired")
    revised = store.revise_claim(claim.version_id, {"confidence": 0.95})

    records = store.get_provenance(revised.claim_id)
    assert len(records) == 3
    for record in records:
        stored_chunk = store.get_chunk(record.chunk_id)
        stored_doc = store.get_document(record.doc_id)
        assert stored_chunk is not None and stored_chunk.chunk_id == chunk_v1.chunk_id
        assert stored_doc is not None and stored_doc.doc_id == chunk_v1.doc_id
        assert stored_doc.tx_to is not None

    # Mismatched claim_id or bad second provenance rolls back insert_claim atomically.
    other = make_claim(ada, obj="other")
    with pytest.raises(StoreError, match="does not belong"):
        store.insert_claim(other, [provenance(claim, chunk_v1, fixed_clock)])
    with pytest.raises(StoreError):
        store.insert_claim(
            other,
            [
                provenance(other, chunk_v1, fixed_clock),
                provenance(other, chunk_v1, fixed_clock).model_copy(
                    update={"chunk_id": "chk_missing"}
                ),
            ],
        )
    assert store.claim_history(other.claim_id) == []
    assert store.get_provenance(other.claim_id) == []


def test_unsupported_claims_edge_cases_and_re_support(
    store, fixed_clock, add_entity, make_claim, add_document
):
    chunk = add_document("a.md", "facts")
    ada = add_entity("Ada")
    no_prov = make_claim(ada, obj="no_prov")
    superseded = make_claim(ada, obj="sup", status=ClaimStatus.SUPERSEDED)
    closed_only = make_claim(ada, obj="closed_only")
    re_supported = make_claim(ada, obj="re_supported")
    store.insert_claim(no_prov)
    store.insert_claim(superseded, [provenance(superseded, chunk, fixed_clock)])
    store.insert_claim(closed_only)
    p = provenance(re_supported, chunk, fixed_clock, start_offset=0, end_offset=5)
    store.insert_claim(re_supported, [p])

    fixed_clock.advance(HOUR)
    store.close_version(closed_only.version_id)
    store.retire_provenance(chunk.doc_id)

    assert store.get_chunk_provenance(chunk.chunk_id, live_only=True) == []
    assert len(store.get_chunk_provenance(chunk.chunk_id, live_only=False)) == 2
    unsupported_ids = {c.claim_id for c in store.list_unsupported_claims()}
    assert unsupported_ids == {no_prov.claim_id, superseded.claim_id, re_supported.claim_id}

    # Re-adding live provenance after retirement restores support.
    fixed_clock.advance(HOUR)
    store.add_provenance(p.model_copy(update={"added_at": fixed_clock.now()}))
    assert re_supported.claim_id not in {c.claim_id for c in store.list_unsupported_claims()}
    assert len(store.get_provenance(re_supported.claim_id, live_only=True)) == 1
    assert len(store.get_provenance(re_supported.claim_id, live_only=False)) == 2


def test_claim_links_multiple_kinds_and_validation(store, fixed_clock, add_entity, make_claim):
    ada = add_entity("Ada")
    first, second = make_claim(ada, obj="a"), make_claim(ada, obj="b")
    store.insert_claim(first)
    store.insert_claim(second)
    sup = ClaimLink(
        from_claim_id=first.claim_id,
        to_claim_id=second.claim_id,
        kind=LinkKind.SUPERSEDED_BY,
        tx_from=fixed_clock.now(),
    )
    cor = sup.model_copy(update={"kind": LinkKind.CORROBORATED_BY})
    store.add_claim_link(sup)
    store.add_claim_link(cor)

    assert store.get_claim_links(first.claim_id) == [sup, cor]
    assert store.get_claim_links(first.claim_id, kind=LinkKind.CORROBORATED_BY) == [cor]
    assert store.get_claim_links("clm_missing") == []
    with pytest.raises(StoreError):
        store.add_claim_link(sup.model_copy(update={"from_claim_id": "clm_missing"}))


def test_concurrent_revise_claim_prevents_lost_updates(tmp_path, fixed_clock):
    with DuckDBStore(tmp_path / "race.duckdb", clock=fixed_clock, embed_dim=3) as store:
        ada = store.add_entity(
            Entity(
                name="Ada",
                norm_name="ada",
                type="person",
                created_at=fixed_clock.now(),
                updated_at=fixed_clock.now(),
            )
        )
        claim = Claim(
            subject_id=ada.entity_id,
            predicate="works_at",
            object_literal="acme",
            object_norm="acme",
            valid_from=fixed_clock.now(),
            tx_from=fixed_clock.now(),
            confidence=0.5,
        )
        store.insert_claim(claim)
        fixed_clock.advance(HOUR)

        barrier = threading.Barrier(2)
        successes: list[Claim] = []
        failures: list[StoreError] = []

        def worker(conf: float) -> None:
            barrier.wait()
            try:
                successes.append(store.revise_claim(claim.version_id, {"confidence": conf}))
            except StoreError as err:
                failures.append(err)

        threads = [
            threading.Thread(target=worker, args=(0.8,)),
            threading.Thread(target=worker, args=(0.9,)),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert len(successes) == 1
        assert len(failures) == 1
        assert len(store.claim_history(claim.claim_id)) == 2


def test_entities_claims_provenance_and_links_persist_across_reopen(tmp_path, fixed_clock):
    path = tmp_path / "persist_claims.duckdb"
    t0 = fixed_clock.now()
    with DuckDBStore(path, clock=fixed_clock, embed_model_id="m", embed_dim=3) as store:
        ada = store.add_entity(
            Entity(
                name="Ada",
                norm_name="Ada",
                type="person",
                embedding=[1.0, 0.0, 0.0],
                created_at=t0,
                updated_at=t0,
            )
        )
        alias_ent = store.add_entity(
            Entity(
                name="Countess",
                norm_name="Countess",
                type="person",
                canonical_id=ada.entity_id,
                created_at=t0,
                updated_at=t0,
            )
        )
        alias = EntityAlias(
            entity_id=alias_ent.entity_id,
            alias="A. L.",
            norm_alias="A. L.",
            source=AliasSource.MERGE,
            added_at=t0,
        )
        store.add_alias(alias)
        doc = Document(
            source_id="src_1", path="p.md", content_hash="h", mtime=t0, tx_from=t0
        )
        chunk = store.put_document(
            doc, [Chunk(ord=0, text="Ada", text_hash="h", start_offset=0, end_offset=3)]
        ).chunks[0]
        c1 = Claim(
            subject_id=alias_ent.entity_id,
            predicate="works_at",
            object_literal="acme",
            object_norm="acme",
            valid_from=t0,
            tx_from=t0,
            confidence=0.8,
        )
        c2 = Claim(
            subject_id=ada.entity_id,
            predicate="works_at",
            object_literal="beta",
            object_norm="beta",
            valid_from=t0 + HOUR,
            tx_from=t0,
            confidence=0.9,
        )
        prov = provenance(c1, chunk, fixed_clock, start_offset=0, end_offset=3, quote="Ada")
        store.insert_claim(c1, [prov])
        store.insert_claim(c2)
        fixed_clock.advance(HOUR)
        c1_v2 = store.revise_claim(c1.version_id, {"status": ClaimStatus.SUPERSEDED})
        link = ClaimLink(
            from_claim_id=c1.claim_id,
            to_claim_id=c2.claim_id,
            kind=LinkKind.SUPERSEDED_BY,
            tx_from=fixed_clock.now(),
        )
        store.add_claim_link(link)

    with DuckDBStore(path, clock=fixed_clock, embed_model_id="m", embed_dim=3) as reopened:
        assert reopened.find_entities("a. l.") == [ada]
        assert reopened.get_canonical_entity(alias_ent.entity_id) == ada
        assert reopened.claim_history(c1.claim_id)[1] == c1_v2
        assert reopened.find_active(ClaimKey(alias_ent.entity_id, "works_at")) == [c2]
        assert reopened.get_provenance(c1.claim_id) == [prov]
        assert reopened.get_claim_links(c1.claim_id) == [link]


def test_sql_injection_payloads_on_entities_claims_provenance_and_links(
    store, fixed_clock, add_document
):
    payload = "'; DROP TABLE claims; --"
    t0 = fixed_clock.now()
    ent = store.add_entity(
        Entity(
            entity_id=payload,
            name=payload,
            norm_name=payload,
            type=payload,
            created_at=t0,
            updated_at=t0,
        )
    )
    store.add_alias(
        EntityAlias(
            entity_id=ent.entity_id,
            alias=payload,
            norm_alias=payload,
            added_at=t0,
        )
    )
    chunk = add_document("safe.md", payload)
    claim = Claim(
        claim_id=payload,
        subject_id=ent.entity_id,
        predicate=payload,
        object_literal=payload,
        object_norm=payload,
        valid_from=t0,
        tx_from=t0,
        confidence=0.7,
        cause=payload,
    )
    prov = provenance(claim, chunk, fixed_clock, quote=payload).model_copy(
        update={"extractor_model": payload}
    )
    store.insert_claim(claim, [prov])

    assert store.find_entities(payload, type=payload) == [ent]
    assert store.find_active(ClaimKey(ent.entity_id, payload)) == [claim]
    assert store.list_claims(ent.entity_id, predicate=payload) == [claim]
    assert store.get_provenance(claim.claim_id) == [prov]


def test_list_entity_names_maps_members_and_aliases_to_canonical_oldest_first(
    store, fixed_clock, add_entity
):
    assert store.list_entity_names() == []

    ada = add_entity("Ada Lovelace", type="person")
    fixed_clock.advance(HOUR)
    countess = add_entity("Countess", type="legacy_type", canonical_id=ada.entity_id)
    bob = add_entity("Bob", type="person")
    store.add_alias(
        EntityAlias(
            entity_id=ada.entity_id,
            alias="A. Lovelace",
            norm_alias="A. Lovelace",
            added_at=fixed_clock.now(),
        )
    )
    store.add_alias(
        EntityAlias(
            entity_id=countess.entity_id,
            alias="Augusta King",
            norm_alias="Augusta King",
            added_at=fixed_clock.now(),
        )
    )
    # Duplicate normalized name across alias and member should appear only once.
    store.add_alias(
        EntityAlias(
            entity_id=ada.entity_id,
            alias="COUNTESS",
            norm_alias="countess",
            added_at=fixed_clock.now(),
        )
    )

    assert store.list_entity_names() == [
        EntityName(ada.entity_id, "person", "a. lovelace"),
        EntityName(ada.entity_id, "person", "ada lovelace"),
        EntityName(ada.entity_id, "person", "augusta king"),
        EntityName(ada.entity_id, "person", "countess"),
        EntityName(bob.entity_id, "person", "bob"),
    ]
