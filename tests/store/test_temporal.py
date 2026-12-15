from datetime import UTC, datetime, timedelta, timezone

import pytest

from agentmem.models import Claim, ClaimLink, ClaimStatus, Entity, LinkKind
from agentmem.store.base import ClaimKey, StoreError
from agentmem.store.duckdb_store import DuckDBStore

HOUR = timedelta(hours=1)
Y2020 = datetime(2020, 1, 1, tzinfo=UTC)
Y2022 = datetime(2022, 1, 1, tzinfo=UTC)
Y2024 = datetime(2024, 1, 1, tzinfo=UTC)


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
                norm_name=name,
                type="person",
                created_at=fixed_clock.now(),
                updated_at=fixed_clock.now(),
                **extra,
            )
        )

    return add


@pytest.fixture
def add_claim(store, fixed_clock):
    def add(subject, obj, valid_from, predicate="works_at", **extra):
        claim = Claim(
            subject_id=subject.entity_id,
            predicate=predicate,
            object_literal=obj,
            object_norm=obj,
            valid_from=valid_from,
            tx_from=fixed_clock.now(),
            confidence=0.8,
            **extra,
        )
        store.insert_claim(claim)
        return claim

    return add


@pytest.fixture
def supersede(store, fixed_clock):
    def apply(old, new):
        revised = store.revise_claim(
            old.version_id, {"valid_to": new.valid_from, "status": ClaimStatus.SUPERSEDED}
        )
        store.add_claim_link(
            ClaimLink(
                from_claim_id=old.claim_id,
                to_claim_id=new.claim_id,
                kind=LinkKind.SUPERSEDED_BY,
                tx_from=fixed_clock.now(),
            )
        )
        return revised

    return apply


@pytest.fixture
def job_change(fixed_clock, add_entity, add_claim, supersede):
    """Ada at acme from 2020; an hour later the system learns of globex from 2022."""
    ada = add_entity("ada")
    before = fixed_clock.now()
    acme = add_claim(ada, "acme", Y2020)
    fixed_clock.advance(HOUR)
    learned = fixed_clock.now()
    globex = add_claim(ada, "globex", Y2022)
    supersede(acme, globex)
    return ada, before, learned


def objects(claims):
    return [claim.object_literal for claim in claims]


def test_current_returns_only_open_active_rows(store, fixed_clock, add_entity, add_claim):
    ada = add_entity("ada")
    add_claim(ada, "current", Y2020)
    add_claim(ada, "ended", Y2020, valid_to=Y2022)
    for status in (ClaimStatus.SUPERSEDED, ClaimStatus.ARCHIVED, ClaimStatus.RETRACTED):
        add_claim(ada, status.value, Y2020, status=status)
    closed = add_claim(ada, "closed", Y2020)
    store.close_version(closed.version_id)

    assert objects(store.query_current(ada.entity_id)) == ["current"]


def test_current_filters_by_predicate(store, add_entity, add_claim):
    ada = add_entity("ada")
    add_claim(ada, "acme", Y2020)
    add_claim(ada, "london", Y2022, predicate="lives_in")

    assert objects(store.query_current(ada.entity_id)) == ["acme", "london"]
    assert objects(store.query_current(ada.entity_id, predicate="lives_in")) == ["london"]
    assert objects(store.find_active(ClaimKey(ada.entity_id, "lives_in"))) == ["london"]


def test_as_of_includes_superseded_claims(store, job_change):
    ada, _, _ = job_change

    assert objects(store.query_as_of(ada.entity_id, Y2020)) == ["acme"]
    assert objects(store.query_as_of(ada.entity_id, Y2022 - HOUR)) == ["acme"]
    assert objects(store.query_as_of(ada.entity_id, Y2022)) == ["globex"]
    assert objects(store.query_as_of(ada.entity_id, Y2024)) == ["globex"]
    assert store.query_as_of(ada.entity_id, Y2020 - HOUR) == []
    assert store.query_as_of(ada.entity_id, Y2020, predicate="lives_in") == []


def test_as_of_excludes_archived_and_retracted(store, add_entity, add_claim):
    ada = add_entity("ada")
    add_claim(ada, "archived", Y2020, status=ClaimStatus.ARCHIVED)
    add_claim(ada, "retracted", Y2020, status=ClaimStatus.RETRACTED)

    assert store.query_as_of(ada.entity_id, Y2022) == []


def test_as_of_accepts_any_time_zone(store, job_change):
    ada, _, _ = job_change
    at = Y2022.astimezone(timezone(timedelta(hours=-5)))

    assert objects(store.query_as_of(ada.entity_id, at)) == ["globex"]


def test_known_at_returns_what_was_believed_then(store, job_change):
    ada, before, learned = job_change

    assert objects(store.query_current(ada.entity_id, known_at=before)) == ["acme"]
    assert objects(store.query_current(ada.entity_id, known_at=learned - HOUR / 2)) == ["acme"]
    assert objects(store.query_current(ada.entity_id, known_at=learned)) == ["globex"]
    assert store.query_current(ada.entity_id, known_at=before - HOUR) == []


def test_known_at_combines_with_as_of(store, job_change):
    ada, before, learned = job_change

    assert objects(store.query_as_of(ada.entity_id, Y2024, known_at=before)) == ["acme"]
    assert objects(store.query_as_of(ada.entity_id, Y2024, known_at=learned)) == ["globex"]
    assert objects(store.query_as_of(ada.entity_id, Y2020, known_at=learned)) == ["acme"]


def test_timeline_is_ordered_by_valid_from_with_links(store, add_entity, add_claim, supersede):
    ada = add_entity("ada")
    globex = add_claim(ada, "globex", Y2022)
    acme = add_claim(ada, "acme", Y2020)  # learned later, true earlier
    initech = add_claim(ada, "initech", Y2024)
    supersede(acme, globex)
    supersede(store.get_claim(globex.claim_id), initech)

    entries = store.query_timeline(ada.entity_id, predicate="works_at")

    assert objects([entry.claim for entry in entries]) == ["acme", "globex", "initech"]
    assert [[link.to_claim_id for link in entry.superseded_by] for entry in entries] == [
        [globex.claim_id],
        [initech.claim_id],
        [],
    ]
    assert entries[0].superseded_by[0].from_claim_id == acme.claim_id


def test_timeline_has_one_entry_per_claim_and_every_status(store, add_entity, add_claim):
    ada = add_entity("ada")
    old = add_claim(ada, "old", Y2020, status=ClaimStatus.RETRACTED)
    targets = [add_claim(ada, name, Y2022) for name in ("a", "b")]
    for target in targets:
        store.add_claim_link(
            ClaimLink(
                from_claim_id=old.claim_id,
                to_claim_id=target.claim_id,
                kind=LinkKind.SUPERSEDED_BY,
                tx_from=old.tx_from,
            )
        )
    store.add_claim_link(
        ClaimLink(
            from_claim_id=targets[0].claim_id,
            to_claim_id=targets[1].claim_id,
            kind=LinkKind.CORROBORATED_BY,
            tx_from=old.tx_from,
        )
    )

    entries = store.query_timeline(ada.entity_id)

    assert objects([entry.claim for entry in entries]) == ["old", "a", "b"]
    assert {link.to_claim_id for link in entries[0].superseded_by} == {
        target.claim_id for target in targets
    }
    assert entries[1].superseded_by == ()


def test_queries_cover_merged_aliases(store, add_entity, add_claim):
    ada = add_entity("ada")
    alias = add_entity("a. lovelace", canonical_id=ada.entity_id)
    other = add_entity("grace")
    add_claim(ada, "acme", Y2020)
    add_claim(alias, "globex", Y2022)
    add_claim(other, "navy", Y2020)

    for entity in (ada, alias):
        timeline = store.query_timeline(entity.entity_id, predicate="works_at")
        assert objects([entry.claim for entry in timeline]) == ["acme", "globex"]
        assert objects(store.query_current(entity.entity_id)) == ["acme", "globex"]
        assert objects(store.query_as_of(entity.entity_id, Y2024)) == ["acme", "globex"]


def test_unknown_entity_finds_nothing(store):
    assert store.query_current("ent_missing") == []
    assert store.query_as_of("ent_missing", Y2020) == []
    assert store.query_timeline("ent_missing") == []


def test_naive_times_are_rejected(store):
    naive = datetime(2020, 1, 1)

    with pytest.raises(StoreError, match="valid_at"):
        store.query_as_of("ent_x", naive)
    with pytest.raises(StoreError, match="known_at"):
        store.query_current("ent_x", known_at=naive)
    with pytest.raises(StoreError, match="known_at"):
        store.query_as_of("ent_x", Y2020, known_at=naive)
