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
    old = add_claim(ada, "old", Y2020, status=ClaimStatus.SUPERSEDED)
    # Distinct valid_from: ids made in the same millisecond do not sort by creation order.
    targets = [add_claim(ada, "a", Y2022), add_claim(ada, "b", Y2024)]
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


def test_timeline_drops_links_to_claims_that_are_no_longer_current(
    store, add_entity, add_claim, supersede
):
    ada = add_entity("ada")
    old = add_claim(ada, "old", Y2020)
    mid = add_claim(ada, "mid", Y2022)
    latest = add_claim(ada, "latest", Y2024)
    supersede(old, mid)
    revised_mid = supersede(mid, latest)

    # A retracted successor leaves its predecessors' links, but they no longer describe a chain.
    store.revise_claim(revised_mid.version_id, {"status": ClaimStatus.RETRACTED})

    entries = {entry.claim.object_literal: entry for entry in store.query_timeline(ada.entity_id)}
    assert entries["old"].superseded_by == ()
    # A retracted source shows no links either, whatever their targets.
    assert entries["mid"].superseded_by == ()
    assert entries["latest"].superseded_by == ()


def test_timeline_drops_links_to_earlier_claims(store, add_entity, add_claim, fixed_clock):
    ada = add_entity("ada")
    late = add_claim(ada, "late", Y2024, status=ClaimStatus.SUPERSEDED)
    early = add_claim(ada, "early", Y2020)
    store.add_claim_link(
        ClaimLink(
            from_claim_id=late.claim_id,
            to_claim_id=early.claim_id,
            kind=LinkKind.SUPERSEDED_BY,
            tx_from=fixed_clock.now(),
        )
    )

    # A reorder left this link pointing backwards in valid time.
    entries = {entry.claim.object_literal: entry for entry in store.query_timeline(ada.entity_id)}
    assert entries["late"].superseded_by == ()


def test_timeline_shows_no_link_for_an_active_claim(store, add_entity, add_claim, fixed_clock):
    ada = add_entity("ada")
    active = add_claim(ada, "active", Y2020)
    target = add_claim(ada, "target", Y2022)
    store.add_claim_link(
        ClaimLink(
            from_claim_id=active.claim_id,
            to_claim_id=target.claim_id,
            kind=LinkKind.SUPERSEDED_BY,
            tx_from=fixed_clock.now(),
        )
    )

    entries = {entry.claim.object_literal: entry for entry in store.query_timeline(ada.entity_id)}
    assert entries["active"].superseded_by == ()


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


def test_current_orders_by_valid_from(store, add_entity, add_claim):
    ada = add_entity("ada")
    add_claim(ada, "later", Y2024, predicate="skill")
    add_claim(ada, "earliest", Y2020, predicate="skill")
    add_claim(ada, "middle", Y2022, predicate="skill")

    assert objects(store.query_current(ada.entity_id, predicate="skill")) == [
        "earliest",
        "middle",
        "later",
    ]


def test_as_of_handles_bounded_active_zero_width_and_closed_versions(
    store, fixed_clock, add_entity, add_claim
):
    ada = add_entity("ada")
    add_claim(ada, "bounded", Y2020, valid_to=Y2022)
    add_claim(ada, "instant", Y2022, valid_to=Y2022)
    closed = add_claim(ada, "closed", Y2020)
    fixed_clock.advance(HOUR)
    store.close_version(closed.version_id)

    assert objects(store.query_as_of(ada.entity_id, Y2020)) == ["bounded"]
    assert store.query_as_of(ada.entity_id, Y2022) == []


def test_known_at_returns_exact_version_across_revisions_and_retraction(
    store, fixed_clock, add_entity, add_claim, supersede
):
    """Claims stay visible to known_at queries before supersession, archival or retraction."""
    ada = add_entity("ada")
    t0 = fixed_clock.now()
    acme_v1 = add_claim(ada, "acme", Y2020)
    hobby_v1 = add_claim(ada, "chess", Y2020, predicate="hobby")

    fixed_clock.advance(HOUR)
    t1 = fixed_clock.now()
    acme_v2 = store.revise_claim(acme_v1.version_id, {"confidence": 0.9})

    fixed_clock.advance(HOUR)
    t2 = fixed_clock.now()
    globex = add_claim(ada, "globex", Y2022)
    acme_v3 = supersede(acme_v2, globex)
    store.revise_claim(hobby_v1.version_id, {"status": ClaimStatus.ARCHIVED})

    fixed_clock.advance(HOUR)
    t3 = fixed_clock.now()
    store.revise_claim(acme_v3.version_id, {"status": ClaimStatus.RETRACTED})

    # At t0: v1 with original confidence; hobby is active.
    assert [c.version_id for c in store.query_current(ada.entity_id, known_at=t0)] == [
        acme_v1.version_id,
        hobby_v1.version_id,
    ]
    assert store.query_as_of(ada.entity_id, Y2020, predicate="works_at", known_at=t0) == [
        acme_v1.model_copy(update={"tx_to": t1})
    ]

    # At t1: confidence revision v2 is visible; v1 is closed.
    acme_v2_closed = acme_v2.model_copy(update={"tx_to": t2})
    assert store.query_current(ada.entity_id, predicate="works_at", known_at=t1) == [acme_v2_closed]
    assert store.query_as_of(ada.entity_id, Y2020, predicate="works_at", known_at=t1) == [
        acme_v2_closed
    ]

    # At t2: acme was superseded (v3), globex is current, hobby is archived.
    acme_v3_closed = acme_v3.model_copy(update={"tx_to": t3})
    assert store.query_current(ada.entity_id, known_at=t2) == [globex]
    assert store.query_as_of(ada.entity_id, Y2020, predicate="works_at", known_at=t2) == [
        acme_v3_closed
    ]
    assert store.query_as_of(ada.entity_id, Y2020, predicate="hobby", known_at=t2) == []

    # At t3: acme is retracted, so excluded from as-of at t3, yet still visible at t2.
    assert store.query_as_of(ada.entity_id, Y2020, predicate="works_at", known_at=t3) == []
    assert store.query_as_of(ada.entity_id, Y2020, predicate="works_at") == []
    assert store.query_as_of(ada.entity_id, Y2020, predicate="works_at", known_at=t2) == [
        acme_v3_closed
    ]


def test_known_at_same_timestamp_revision_and_non_utc_timezone(
    store, fixed_clock, add_entity, add_claim
):
    ada = add_entity("ada")
    t0 = fixed_clock.now()
    v1 = add_claim(ada, "acme", Y2020)
    # Revised without advancing clock: v1 has [t0, t0), v2 has [t0, None).
    v2 = store.revise_claim(v1.version_id, {"confidence": 0.9})

    t0_ist = t0.astimezone(timezone(timedelta(hours=5, minutes=30)))
    assert store.query_current(ada.entity_id, known_at=t0_ist) == [v2]
    assert store.query_as_of(ada.entity_id, Y2020, known_at=t0_ist) == [v2]


def test_timeline_filters_by_predicate_excludes_closed_and_includes_all_open_statuses(
    store, fixed_clock, add_entity, add_claim
):
    ada = add_entity("ada")
    add_claim(ada, "active", Y2020, predicate="works_at")
    add_claim(ada, "superseded", Y2020 + HOUR, predicate="works_at", status=ClaimStatus.SUPERSEDED)
    add_claim(ada, "archived", Y2022, predicate="works_at", status=ClaimStatus.ARCHIVED)
    add_claim(ada, "retracted", Y2024, predicate="works_at", status=ClaimStatus.RETRACTED)
    add_claim(ada, "london", Y2020, predicate="lives_in")
    closed = add_claim(ada, "closed", Y2020, predicate="works_at")
    fixed_clock.advance(HOUR)
    store.close_version(closed.version_id)

    works = store.query_timeline(ada.entity_id, predicate="works_at")
    lives = store.query_timeline(ada.entity_id, predicate="lives_in")

    assert objects([entry.claim for entry in works]) == [
        "active",
        "superseded",
        "archived",
        "retracted",
    ]
    assert objects([entry.claim for entry in lives]) == ["london"]


def test_timeline_and_known_at_across_chained_merged_aliases_with_links(
    store, fixed_clock, add_entity, add_claim, supersede
):
    ada = add_entity("ada")
    alias = add_entity("a. lovelace", canonical_id=ada.entity_id)
    chained = add_entity("countess", canonical_id=alias.entity_id)

    t0 = fixed_clock.now()
    acme = add_claim(ada, "acme", Y2020)
    fixed_clock.advance(HOUR)
    t1 = fixed_clock.now()
    globex = add_claim(alias, "globex", Y2022)
    supersede(acme, globex)
    add_claim(chained, "london", Y2024, predicate="lives_in")

    for entity in (ada, alias, chained):
        entries = store.query_timeline(entity.entity_id, predicate="works_at")
        assert objects([entry.claim for entry in entries]) == ["acme", "globex"]
        assert len(entries[0].superseded_by) == 1
        link = entries[0].superseded_by[0]
        assert link.from_claim_id == acme.claim_id
        assert link.to_claim_id == globex.claim_id
        assert link.kind is LinkKind.SUPERSEDED_BY
        assert link.tx_from == t1
        assert entries[1].superseded_by == ()

        assert objects(
            store.query_current(entity.entity_id, predicate="works_at", known_at=t0)
        ) == ["acme"]
        assert objects(
            store.query_as_of(entity.entity_id, Y2024, predicate="works_at", known_at=t0)
        ) == ["acme"]
        assert objects(
            store.query_as_of(entity.entity_id, Y2024, predicate="works_at", known_at=t1)
        ) == ["globex"]
        assert objects(store.query_current(entity.entity_id, predicate="lives_in")) == ["london"]
