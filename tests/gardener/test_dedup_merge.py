from datetime import UTC, datetime, timedelta

import pytest

from agentmem.extract.predicates import PredicateRegistry
from agentmem.gardener.contradictions import resolve
from agentmem.gardener.dedup import MergeError, merge, undo
from agentmem.models import AliasSource, Claim, ClaimStatus, Entity, EntityAlias
from agentmem.store.base import ClaimKey
from agentmem.store.duckdb_store import DuckDBStore

REGISTRY = PredicateRegistry.load()


@pytest.fixture
def store(fixed_clock):
    with DuckDBStore(":memory:", clock=fixed_clock, embed_model_id="m", embed_dim=3) as opened:
        yield opened


@pytest.fixture
def add_entity(store, fixed_clock):
    def add(name, type="person"):
        now = fixed_clock.now()
        return store.add_entity(
            Entity(name=name, norm_name=name, type=type, created_at=now, updated_at=now)
        )

    return add


@pytest.fixture
def add_claim(store, fixed_clock):
    def add(subject, obj, predicate="works_at", valid_from=None):
        fixed_clock.advance(timedelta(hours=1))
        now = fixed_clock.now()
        claim = Claim(
            subject_id=subject.entity_id,
            predicate=predicate,
            object_literal=obj,
            object_norm=obj,
            valid_from=valid_from or now,
            tx_from=now,
            confidence=0.6,
        )
        store.insert_claim(claim)
        return claim.claim_id

    return add


def state(store, *entities):
    return [
        (e.entity_id, e.canonical_id, e.merged_into)
        for e in (store.get_entity(x.entity_id) for x in entities)
        if e is not None
    ]


def merge_(store, clock, winner, losers, **kw):
    ids = [x.entity_id for x in losers]
    return merge(store, winner.entity_id, ids, "test", 0.9, clock=clock, **kw)


def test_merge_shares_claims_and_names_as_aliases(store, fixed_clock, add_entity, add_claim):
    ada, ada2 = add_entity("ada"), add_entity("ada l")
    add_claim(ada, "acme", "lives_in")
    add_claim(ada2, "bio", "knows")

    record = merge_(store, fixed_clock, ada, [ada2])

    assert record.winner_id == ada.entity_id and record.loser_ids == [ada2.entity_id]
    assert {c.object_literal for c in store.list_claims(ada.entity_id)} == {"acme", "bio"}
    assert {c.object_literal for c in store.list_claims(ada2.entity_id)} == {"acme", "bio"}
    assert [e.entity_id for e in store.find_entities("ada l")] == [ada.entity_id]
    merged = [a for a in store.list_aliases(ada.entity_id) if a.source is AliasSource.MERGE]
    assert [a.alias for a in merged] == ["ada l"]
    assert store.get_entity(ada2.entity_id).merged_into == ada.entity_id
    assert store.get_merge(record.merge_id) is not None


def test_chained_merges_point_directly_at_the_final_winner(store, fixed_clock, add_entity):
    a, b, c = add_entity("a"), add_entity("b"), add_entity("c")
    merge_(store, fixed_clock, b, [a])
    merge_(store, fixed_clock, c, [b])
    assert {e.canonical_id for e in (store.get_entity(x.entity_id) for x in (a, b, c))} == {
        c.entity_id
    }


def test_merging_an_already_merged_loser_uses_its_canonical_entity(store, fixed_clock, add_entity):
    a, b, c = add_entity("a"), add_entity("b"), add_entity("c")
    merge_(store, fixed_clock, b, [a])
    record = merge_(store, fixed_clock, c, [a])
    assert record.loser_ids == [b.entity_id]
    assert store.get_entity(a.entity_id).canonical_id == c.entity_id


def test_different_types_never_merge(store, fixed_clock, add_entity):
    person, place = add_entity("paris", "person"), add_entity("paris", "place")
    with pytest.raises(MergeError):
        merge_(store, fixed_clock, person, [place])
    assert state(store, person, place) == [
        (person.entity_id, person.entity_id, None),
        (place.entity_id, place.entity_id, None),
    ]
    assert store.list_merges() == []


def test_nothing_to_merge_raises(store, fixed_clock, add_entity):
    a = add_entity("a")
    with pytest.raises(MergeError):
        merge_(store, fixed_clock, a, [a])
    with pytest.raises(MergeError):
        merge(store, a.entity_id, ["ent_missing"], "t", 0.5, clock=fixed_clock)


def test_undo_restores_entities_aliases_and_claims(store, fixed_clock, add_entity, add_claim):
    a, b = add_entity("a"), add_entity("b")
    add_claim(a, "x", "lives_in")
    add_claim(b, "y", "knows")
    before = (
        state(store, a, b),
        store.list_aliases(a.entity_id),
        store.list_aliases(b.entity_id),
        store.list_claims(a.entity_id),
        store.list_claims(b.entity_id),
    )
    record = merge_(store, fixed_clock, a, [b])
    fixed_clock.advance(timedelta(hours=1))

    undone = undo(store, record.merge_id, registry=REGISTRY)

    assert undone.undone_at is not None
    after = (
        state(store, a, b),
        store.list_aliases(a.entity_id),
        store.list_aliases(b.entity_id),
        store.list_claims(a.entity_id),
        store.list_claims(b.entity_id),
    )
    def strip(claims):
        # Resolution only marks a claim consolidated (a new version row of the same claim).
        return [(c.claim_id, c.object_norm, c.status, c.valid_to) for c in claims]

    assert after[:3] == before[:3]
    assert strip(after[3]) == strip(before[3]) and strip(after[4]) == strip(before[4])
    assert store.find_entities("b")[0].entity_id == b.entity_id
    with pytest.raises(MergeError):
        undo(store, record.merge_id)


def test_undo_of_inner_chain_merge_keeps_members_with_their_parent(
    store, fixed_clock, add_entity
):
    a, b, c = add_entity("a"), add_entity("b"), add_entity("c")
    first = merge_(store, fixed_clock, b, [a])
    second = merge_(store, fixed_clock, c, [b])
    fixed_clock.advance(timedelta(hours=1))

    undo(store, second.merge_id)
    assert state(store, a, b, c) == [
        (a.entity_id, b.entity_id, b.entity_id),
        (b.entity_id, b.entity_id, None),
        (c.entity_id, c.entity_id, None),
    ]
    undo(store, first.merge_id)
    assert state(store, a, b, c) == [(x.entity_id, x.entity_id, None) for x in (a, b, c)]


def test_undo_of_earlier_merge_while_later_one_stands(store, fixed_clock, add_entity):
    a, b, c = add_entity("a"), add_entity("b"), add_entity("c")
    first = merge_(store, fixed_clock, b, [a])
    merge_(store, fixed_clock, c, [b])
    fixed_clock.advance(timedelta(hours=1))
    undo(store, first.merge_id)
    assert state(store, a, b, c) == [
        (a.entity_id, a.entity_id, None),
        (b.entity_id, c.entity_id, c.entity_id),
        (c.entity_id, c.entity_id, None),
    ]


def test_merge_creating_contradiction_supersedes_without_deleting(
    store, fixed_clock, add_entity, add_claim
):
    a, b = add_entity("a"), add_entity("b")
    old = add_claim(a, "acme", valid_from=datetime(2019, 1, 1, tzinfo=UTC))
    new = add_claim(b, "globex", valid_from=datetime(2022, 1, 1, tzinfo=UTC))
    resolve(store, REGISTRY, [ClaimKey(a.entity_id, "works_at"), ClaimKey(b.entity_id, "works_at")])
    versions_before = len(store.claim_history(old)) + len(store.claim_history(new))

    merge_(store, fixed_clock, a, [b], registry=REGISTRY)

    assert store.get_claim(old).status is ClaimStatus.SUPERSEDED
    assert store.get_claim(old).valid_to is not None
    assert store.get_claim(new).status is ClaimStatus.ACTIVE
    assert [(link.from_claim_id, link.to_claim_id) for link in store.get_claim_links(old)] == [
        (old, new)
    ]
    assert len(store.claim_history(old)) + len(store.claim_history(new)) >= versions_before
    assert store.get_claim(old) is not None


def test_remove_merge_alias_keeps_extracted_aliases(store, fixed_clock, add_entity):
    a = add_entity("a")
    now = fixed_clock.now()
    store.add_alias(EntityAlias(entity_id=a.entity_id, alias="al", norm_alias="al", added_at=now))
    assert store.remove_merge_alias(a.entity_id, "al") is False
    assert len(store.list_aliases(a.entity_id)) == 1


def test_undo_reopens_claims_the_merge_had_superseded(
    store, fixed_clock, add_entity, add_claim
):
    """AC3 in the AC5 scenario: undo restores the claim results the merge changed."""
    a, b = add_entity("a"), add_entity("b")
    old = add_claim(a, "acme", valid_from=datetime(2019, 1, 1, tzinfo=UTC))
    new = add_claim(b, "globex", valid_from=datetime(2022, 1, 1, tzinfo=UTC))
    resolve(store, REGISTRY, [ClaimKey(a.entity_id, "works_at"), ClaimKey(b.entity_id, "works_at")])
    record = merge_(store, fixed_clock, a, [b], registry=REGISTRY)
    assert store.get_claim(old).status is ClaimStatus.SUPERSEDED

    fixed_clock.advance(timedelta(hours=1))
    undo(store, record.merge_id, registry=REGISTRY)

    assert store.get_claim(old).status is ClaimStatus.ACTIVE
    assert store.get_claim(old).valid_to is None
    assert store.get_claim(old).cause is None
    assert store.get_claim(new).status is ClaimStatus.ACTIVE
    assert {c.object_literal for c in store.list_claims(a.entity_id)} == {"acme"}
    assert {c.object_literal for c in store.list_claims(b.entity_id)} == {"globex"}
    assert {c.object_literal for c in store.query_current(a.entity_id, predicate="works_at")} == {
        "acme"
    }
    assert {c.object_literal for c in store.query_current(b.entity_id, predicate="works_at")} == {
        "globex"
    }


def test_undo_restores_every_loser_of_a_multi_loser_merge(
    store, fixed_clock, add_entity, add_claim
):
    a, b, c = add_entity("a"), add_entity("b"), add_entity("c")
    add_claim(a, "x", "lives_in")
    add_claim(b, "y", "knows")
    add_claim(c, "z", "studies")
    before = (
        state(store, a, b, c),
        store.list_aliases(a.entity_id),
        store.list_aliases(b.entity_id),
        store.list_aliases(c.entity_id),
        store.list_claims(a.entity_id),
        store.list_claims(b.entity_id),
        store.list_claims(c.entity_id),
    )

    record = merge(store, a.entity_id, [b.entity_id, c.entity_id], "t", 0.9, clock=fixed_clock)
    assert record.loser_ids == [b.entity_id, c.entity_id]
    assert len(store.list_claims(a.entity_id)) == 3
    fixed_clock.advance(timedelta(hours=1))

    undone = undo(store, record.merge_id, registry=REGISTRY)
    assert undone.undone_at is not None
    after = (
        state(store, a, b, c),
        store.list_aliases(a.entity_id),
        store.list_aliases(b.entity_id),
        store.list_aliases(c.entity_id),
        store.list_claims(a.entity_id),
        store.list_claims(b.entity_id),
        store.list_claims(c.entity_id),
    )
    def strip(claims):
        return [(c.claim_id, c.object_norm, c.status, c.valid_to) for c in claims]

    assert after[:4] == before[:4]
    assert all(strip(p) == strip(q) for p, q in zip(after[4:], before[4:], strict=True))
    assert [e.entity_id for e in store.find_entities("b")] == [b.entity_id]
    assert [e.entity_id for e in store.find_entities("c")] == [c.entity_id]
