import random
from datetime import UTC, datetime, timedelta
from itertools import permutations

import pytest

from agentmem.extract.predicates import PredicateRegistry
from agentmem.gardener.contradictions import ContradictionResolver, ResolveReport, resolve
from agentmem.models import (
    Chunk,
    Claim,
    ClaimStatus,
    Document,
    Entity,
    LinkKind,
    Provenance,
    TimePrecision,
)
from agentmem.store.base import ClaimKey
from agentmem.store.duckdb_store import DuckDBStore

Y2019 = datetime(2019, 1, 1, tzinfo=UTC)
Y2021 = datetime(2021, 1, 1, tzinfo=UTC)
Y2023 = datetime(2023, 1, 1, tzinfo=UTC)


@pytest.fixture
def store(fixed_clock):
    with DuckDBStore(":memory:", clock=fixed_clock, embed_model_id="m", embed_dim=3) as opened:
        yield opened


@pytest.fixture
def add_entity(store, fixed_clock):
    def add(name, **extra):
        now = fixed_clock.now()
        return store.add_entity(
            Entity(name=name, norm_name=name, type="thing", created_at=now, updated_at=now, **extra)
        )

    return add


@pytest.fixture
def ada(add_entity):
    return add_entity("ada")


@pytest.fixture
def add_claim(store, fixed_clock, ada):
    """Insert a claim an hour after the previous one, with its own provenance."""

    def add(obj, valid_from=None, *, predicate="works_at", subject=None, **extra):
        fixed_clock.advance(timedelta(hours=1))
        now = fixed_clock.now()
        claim = Claim(
            subject_id=(subject or ada).entity_id,
            predicate=predicate,
            object_literal=obj,
            object_norm=obj,
            valid_from=valid_from or now,
            valid_from_precision=extra.pop(
                "valid_from_precision", TimePrecision.DAY if valid_from else TimePrecision.UNKNOWN
            ),
            tx_from=now,
            confidence=extra.pop("confidence", 0.6),
            **extra,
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

    return add


@pytest.fixture
def run(store, fixed_clock, ada):
    def run_resolve(predicate="works_at", subject=None):
        fixed_clock.advance(timedelta(hours=1))
        key = ClaimKey((subject or ada).entity_id, predicate)
        return ContradictionResolver(store, PredicateRegistry.load()).resolve([key])

    return run_resolve


def links(store, claim_id, kind):
    return [(x.from_claim_id, x.to_claim_id) for x in store.get_claim_links(claim_id, kind=kind)]


def snapshot(store, ids):
    return [
        (store.claim_history(i), store.get_claim_links(i), store.get_provenance(i)) for i in ids
    ]


def test_same_object_corroborates_one_current_claim(store, add_claim, run, ada):
    first = add_claim("acme", Y2021)
    second = add_claim("acme", confidence=0.5)

    assert run() == ResolveReport(corroborated=1)

    [current] = store.find_active(ClaimKey(ada.entity_id, "works_at"))
    assert current.claim_id == first
    assert current.ref_count == 2
    assert current.confidence == pytest.approx(0.8)
    assert current.valid_from == Y2021
    assert len(store.get_provenance(first)) == 2
    assert links(store, first, LinkKind.CORROBORATED_BY) == [(first, second)]
    assert store.get_claim(second).status is ClaimStatus.ARCHIVED


def test_corroboration_takes_the_earliest_known_date(store, add_claim, run):
    first = add_claim("acme")
    add_claim("acme", Y2019)

    run()

    claim = store.get_claim(first)
    assert (claim.valid_from, claim.valid_from_precision) == (Y2019, TimePrecision.DAY)


def test_newer_value_supersedes_the_old_one(store, add_claim, run):
    old = add_claim("acme", Y2019)
    run()
    new = add_claim("globex", Y2021)

    assert run() == ResolveReport(superseded=1)

    closed = store.get_claim(old)
    assert (closed.valid_to, closed.status) == (Y2021, ClaimStatus.SUPERSEDED)
    assert closed.cause == f"contradiction:{new}"
    assert store.get_claim(new).status is ClaimStatus.ACTIVE
    assert store.get_claim(new).valid_to is None
    assert links(store, old, LinkKind.SUPERSEDED_BY) == [(old, new)]
    assert not closed.needs_review


def test_older_value_is_inserted_as_history(store, add_claim, run):
    current = add_claim("globex", Y2021)
    run()
    older = add_claim("acme", Y2019)

    run()

    historical = store.get_claim(older)
    assert (historical.valid_to, historical.status) == (Y2021, ClaimStatus.SUPERSEDED)
    assert store.get_claim(current).status is ClaimStatus.ACTIVE
    assert links(store, older, LinkKind.SUPERSEDED_BY) == [(older, current)]


def test_value_between_two_others_closes_and_is_closed(store, add_claim, run, ada):
    first = add_claim("acme", Y2019)
    last = add_claim("initech", Y2023)
    run()
    middle = add_claim("globex", Y2021)

    run()

    assert store.get_claim(first).valid_to == Y2021
    assert store.get_claim(middle).valid_to == Y2023
    assert store.get_claim(last).valid_to is None
    [claim] = store.query_as_of(ada.entity_id, datetime(2022, 1, 1, tzinfo=UTC))
    assert claim.claim_id == middle


def test_returning_to_an_earlier_value_is_a_new_claim(store, add_claim, run):
    first = add_claim("acme", Y2019)
    add_claim("globex", Y2021)
    run()
    again = add_claim("acme", Y2023)

    assert run().corroborated == 0
    assert store.get_claim(first).valid_to == Y2021
    assert store.get_claim(again).status is ClaimStatus.ACTIVE


@pytest.mark.parametrize("date", [Y2021, None], ids=["equal", "unknown"])
@pytest.mark.parametrize(("confidence", "review"), [(0.65, True), (0.7, False), (0.9, False)])
def test_ties_go_to_the_later_claim(store, add_claim, run, date, confidence, review):
    old = add_claim("acme", date)
    new = add_claim("globex", date, confidence=confidence)

    run()

    assert store.get_claim(old).status is ClaimStatus.SUPERSEDED
    assert store.get_claim(new).status is ClaimStatus.ACTIVE
    assert store.get_claim(old).needs_review is review
    assert store.get_claim(new).needs_review is review


def test_unknown_dates_ignore_their_timestamps(store, add_claim, run, fixed_clock):
    old = add_claim("acme")
    new = add_claim("globex")
    # A note with an older modification time, seen later, still wins.
    fixed_clock.advance(timedelta(hours=1))
    store.revise_claim(store.get_claim(new).version_id, {"valid_from": Y2019})

    run()

    assert store.get_claim(old).status is ClaimStatus.SUPERSEDED
    assert store.get_claim(new).status is ClaimStatus.ACTIVE


@pytest.mark.parametrize("predicate", ["uses", "some_unlisted_predicate"])
def test_multi_valued_predicates_never_conflict(store, add_claim, run, ada, predicate):
    add_claim("python", Y2019, predicate=predicate)
    add_claim("rust", Y2021, predicate=predicate)
    add_claim("python", Y2023, predicate=predicate)

    assert run(predicate) == ResolveReport(corroborated=1)

    active = store.find_active(ClaimKey(ada.entity_id, predicate))
    assert [c.object_norm for c in active] == ["python", "rust"]
    assert [c.ref_count for c in active] == [2, 1]


def test_merged_subjects_and_objects_are_read_as_one(store, add_claim, run, add_entity, ada):
    alias = add_entity("ada l", canonical_id=ada.entity_id)
    acme = add_entity("acme")
    acme_inc = add_entity("acme inc", canonical_id=acme.entity_id)
    first = add_claim("acme", Y2019, object_entity_id=acme.entity_id)
    add_claim("acme inc", Y2021, subject=alias, object_entity_id=acme_inc.entity_id)

    assert run(subject=alias).corroborated == 1
    [claim] = store.find_active(ClaimKey(ada.entity_id, "works_at"))
    assert claim.claim_id == first


def test_second_run_changes_nothing_and_no_row_is_deleted(store, add_claim, run):
    ids = [
        add_claim("acme", Y2019),
        add_claim("globex", Y2021),
        add_claim("globex", Y2023),
        add_claim("initech"),
        add_claim("hooli"),
    ]
    versions = {i: [v.version_id for v in store.claim_history(i)] for i in ids}
    run()
    for claim_id, before in versions.items():
        assert set(before) <= {v.version_id for v in store.claim_history(claim_id)}
    after = snapshot(store, ids)

    assert run() == ResolveReport()
    assert snapshot(store, ids) == after
    assert store.list_unconsolidated_keys() == []


def test_a_date_taken_from_a_restatement_keeps_its_place_in_a_tie(store, add_claim, run):
    # "globex" is restated for the same date as "acme", after it: the later statement wins.
    globex = add_claim("globex")
    run()
    acme = add_claim("acme", Y2019)
    run()
    add_claim("globex", Y2019)
    run()
    after = snapshot(store, [globex, acme])

    assert run() == ResolveReport()
    assert snapshot(store, [globex, acme]) == after
    assert store.get_claim(globex).status is ClaimStatus.ACTIVE
    assert store.get_claim(acme).status is ClaimStatus.SUPERSEDED


def test_an_inherited_date_does_not_reorder_claims_on_the_next_run(store, add_claim, run):
    first = add_claim("acme", Y2023)
    run()
    other = add_claim("globex", Y2021)
    add_claim("acme", datetime(2035, 1, 1, tzinfo=UTC))
    run()
    add_claim("globex", Y2021)
    run()
    add_claim("acme", Y2021)
    run()
    after = snapshot(store, [first, other])

    assert run() == ResolveReport()
    assert snapshot(store, [first, other]) == after
    assert store.get_claim(first).status is ClaimStatus.ACTIVE


def test_retracted_claims_take_no_part(store, add_claim, run):
    kept = add_claim("acme", Y2019)
    add_claim("globex", Y2021, status=ClaimStatus.RETRACTED)

    run()

    assert store.get_claim(kept).status is ClaimStatus.ACTIVE
    assert store.list_unconsolidated_keys() == []


def test_resolve_function_accepts_repeated_and_unknown_keys(store, add_claim, ada):
    add_claim("acme", Y2019)
    key = ClaimKey(ada.entity_id, "works_at")

    report = resolve(store, PredicateRegistry.load(), [key, key, ClaimKey("ent_none", "works_at")])

    assert report == ResolveReport()


def test_three_way_corroboration_merges_ref_count_confidence_provenance_and_last_ref(
    store, add_claim, run, ada
):
    first = add_claim("acme", Y2021, confidence=0.5, last_referenced_at=Y2019)
    second = add_claim("acme", Y2023, confidence=0.5, last_referenced_at=Y2023)
    third = add_claim("acme", Y2019, confidence=0.5, last_referenced_at=Y2021)

    assert run() == ResolveReport(corroborated=2)

    [current] = store.find_active(ClaimKey(ada.entity_id, "works_at"))
    assert current.claim_id == first
    assert current.valid_from == Y2019
    assert current.ref_count == 3
    assert current.confidence == pytest.approx(0.875)
    assert current.last_referenced_at == Y2023
    assert len(store.get_provenance(first)) == 3
    assert set(links(store, first, LinkKind.CORROBORATED_BY)) == {
        (first, second),
        (first, third),
    }
    assert store.get_claim(second).status is ClaimStatus.ARCHIVED
    assert store.get_claim(third).status is ClaimStatus.ARCHIVED


def test_corroborating_superseded_claim_keeps_it_closed(store, add_claim, run, ada):
    old = add_claim("acme", Y2019, confidence=0.5)
    current = add_claim("globex", Y2021, confidence=0.6)
    run()
    support = add_claim("acme", datetime(2020, 1, 1, tzinfo=UTC), confidence=0.5)

    assert run() == ResolveReport(corroborated=1)

    historical = store.get_claim(old)
    assert (historical.valid_to, historical.status) == (Y2021, ClaimStatus.SUPERSEDED)
    assert historical.ref_count == 2
    assert historical.confidence == pytest.approx(0.75)
    assert len(store.get_provenance(old)) == 2
    assert links(store, old, LinkKind.CORROBORATED_BY) == [(old, support)]
    assert [c.claim_id for c in store.find_active(ClaimKey(ada.entity_id, "works_at"))] == [current]


def test_custom_review_margin_and_flagged_count(store, add_claim, ada):
    old = add_claim("acme", Y2021, confidence=0.5)
    new = add_claim("globex", Y2021, confidence=0.65)
    key = ClaimKey(ada.entity_id, "works_at")

    first_report = resolve(store, PredicateRegistry.load(), [key], review_margin=0.2)
    assert first_report == ResolveReport(superseded=1, flagged=2)
    assert store.get_claim(old).needs_review is True
    assert store.get_claim(new).needs_review is True

    second_report = resolve(store, PredicateRegistry.load(), [key], review_margin=0.2)
    assert second_report == ResolveReport()


def test_multi_valued_ties_never_supersede_or_delete_rows(store, add_claim, run, ada):
    first = add_claim("python", Y2021, predicate="uses")
    second = add_claim("rust", Y2021, predicate="uses")
    third = add_claim("go", predicate="uses")
    before = {i: [v.version_id for v in store.claim_history(i)] for i in (first, second, third)}

    assert run("uses") == ResolveReport()
    assert run("uses") == ResolveReport()

    active = store.find_active(ClaimKey(ada.entity_id, "uses"))
    assert {c.claim_id for c in active} == {first, second, third}
    for claim_id in (first, second, third):
        assert store.get_claim(claim_id).status is ClaimStatus.ACTIVE
        assert links(store, claim_id, LinkKind.SUPERSEDED_BY) == []
        assert set(before[claim_id]) <= {v.version_id for v in store.claim_history(claim_id)}


def test_second_run_is_idempotent_after_unknown_corroborates_known_claim(
    store, add_claim, run, ada
):
    known = add_claim("initech", datetime(2022, 1, 1, tzinfo=UTC))
    run()
    add_claim("initech", Y2023, valid_from_precision=TimePrecision.UNKNOWN)
    other = add_claim("acme", Y2021, valid_from_precision=TimePrecision.UNKNOWN)
    run()
    after = snapshot(store, [known, other])

    assert run() == ResolveReport()
    assert snapshot(store, [known, other]) == after
    assert len(store.find_active(ClaimKey(ada.entity_id, "works_at"))) == 1


def test_second_run_is_idempotent_when_unknown_claim_adopts_known_date(store, add_claim, run, ada):
    first = add_claim("globex")
    second = add_claim("acme", Y2019, valid_from_precision=TimePrecision.UNKNOWN)
    add_claim("acme", Y2021)
    run()
    after = snapshot(store, [first, second])

    assert run() == ResolveReport()
    assert snapshot(store, [first, second]) == after
    assert len(store.find_active(ClaimKey(ada.entity_id, "works_at"))) == 1


@pytest.mark.parametrize("seed", range(40))
def test_second_run_changes_nothing_for_mixed_histories(store, add_claim, run, ada, seed):
    rng = random.Random(seed)  # noqa: S311 - seeded test data, not security
    dates = [None, Y2019, Y2021, Y2023, datetime(2035, 1, 1, tzinfo=UTC)]
    ids = []
    for _ in range(8):
        date = rng.choice(dates)
        precision = TimePrecision.UNKNOWN if date is None or rng.random() < 0.4 else None
        extra = {"valid_from_precision": precision} if precision else {}
        ids.append(add_claim(rng.choice(["acme", "globex", "initech"]), date, **extra))
        if rng.random() < 0.5:
            run()
    run()
    after = snapshot(store, ids)

    assert run() == ResolveReport()
    assert snapshot(store, ids) == after
    assert len(store.find_active(ClaimKey(ada.entity_id, "works_at"))) == 1


def test_older_known_date_does_not_supersede_newer_known_date_across_unknowns(
    store, add_claim, run
):
    add_claim("acme", Y2023)
    add_claim("globex")
    add_claim("initech", Y2019, valid_from_precision=TimePrecision.UNKNOWN)
    older = add_claim("hooli", Y2021)

    run()

    historical = store.get_claim(older)
    assert historical.status is ClaimStatus.SUPERSEDED
    assert historical.valid_to is not None
    assert historical.valid_to <= Y2023


@pytest.mark.parametrize("predicate", ["uses", "works_at"])
@pytest.mark.parametrize("order", list(permutations(["literal", "alias", "bridge"])))
def test_a_bridged_object_is_one_claim_in_any_order(
    store, add_claim, run, add_entity, ada, predicate, order
):
    acme = add_entity("acme")
    inc = add_entity("acme inc", canonical_id=acme.entity_id)
    spellings = {
        "literal": ("acme", None),
        "alias": ("acme inc", inc.entity_id),
        "bridge": ("acme", acme.entity_id),
    }
    for name in order:
        obj, entity_id = spellings[name]
        add_claim(obj, Y2021, predicate=predicate, object_entity_id=entity_id)

    assert run(predicate).corroborated == 2
    assert run(predicate) == ResolveReport()
    assert len(store.find_active(ClaimKey(ada.entity_id, predicate))) == 1


@pytest.mark.parametrize("seed", range(40))
def test_second_run_changes_nothing_for_mixed_spellings(store, add_claim, run, add_entity, seed):
    rng = random.Random(seed)  # noqa: S311 - seeded test data, not security
    acme = add_entity("acme")
    inc = add_entity("acme inc", canonical_id=acme.entity_id)
    spellings = [
        ("acme", None),
        ("acme", acme.entity_id),
        ("acme inc", inc.entity_id),
        ("acme inc", None),
        ("globex", None),
    ]
    predicate = rng.choice(["uses", "works_at"])
    ids = []
    for _ in range(8):
        obj, entity_id = rng.choice(spellings)
        date = rng.choice([None, Y2019, Y2021, Y2023])
        ids.append(add_claim(obj, date, predicate=predicate, object_entity_id=entity_id))
        if rng.random() < 0.5:
            run(predicate)
    run(predicate)
    after = snapshot(store, ids)

    assert run(predicate) == ResolveReport()
    assert snapshot(store, ids) == after


def test_older_historical_claim_sets_cause_and_as_of_timeline(store, add_claim, run, ada):
    current = add_claim("globex", Y2021)
    run()
    older = add_claim("acme", Y2019)

    assert run() == ResolveReport(superseded=1)

    historical = store.get_claim(older)
    assert historical.cause == f"contradiction:{current}"
    assert [
        c.claim_id for c in store.query_as_of(ada.entity_id, datetime(2020, 1, 1, tzinfo=UTC))
    ] == [older]
    assert [c.claim_id for c in store.query_as_of(ada.entity_id, Y2021)] == [current]
    timeline = store.query_timeline(ada.entity_id, predicate="works_at")
    assert [
        (e.claim.claim_id, [link.to_claim_id for link in e.superseded_by]) for e in timeline
    ] == [
        (older, [current]),
        (current, []),
    ]


def test_unknown_dates_with_older_mtime_still_flag_needs_review(store, add_claim, run, fixed_clock):
    old = add_claim("acme", confidence=0.6)
    new = add_claim("globex", confidence=0.65)
    fixed_clock.advance(timedelta(hours=1))
    store.revise_claim(store.get_claim(new).version_id, {"valid_from": Y2019})

    assert run() == ResolveReport(superseded=1, flagged=2)

    closed = store.get_claim(old)
    winner = store.get_claim(new)
    assert closed.status is ClaimStatus.SUPERSEDED
    assert closed.valid_to == closed.valid_from
    assert winner.status is ClaimStatus.ACTIVE
    assert closed.needs_review is True
    assert winner.needs_review is True


def test_distinct_known_dates_do_not_flag_needs_review_for_equal_confidence(store, add_claim, run):
    old = add_claim("acme", Y2019, confidence=0.6)
    new = add_claim("globex", Y2021, confidence=0.6)

    assert run() == ResolveReport(superseded=1, flagged=0)
    assert store.get_claim(old).needs_review is False
    assert store.get_claim(new).needs_review is False


def test_predicate_synonym_resolves_as_single_valued(store, add_claim, run):
    old = add_claim("acme", Y2019, predicate="works_for")
    new = add_claim("globex", Y2021, predicate="works_for")

    assert run("works_for") == ResolveReport(superseded=1)
    assert store.get_claim(old).status is ClaimStatus.SUPERSEDED
    assert store.get_claim(new).status is ClaimStatus.ACTIVE


def test_second_run_is_idempotent_for_multi_valued_bridged_objects(
    store, add_entity, fixed_clock, ada
):
    """Multi-valued claims bridged by object_norm and canonical object_id resolve in one run."""
    acme = add_entity("acme")
    acme_inc = add_entity("acme inc", canonical_id=acme.entity_id)

    def insert_at(obj, valid_from, tx_from, *, object_entity_id=None):
        claim = Claim(
            subject_id=ada.entity_id,
            predicate="uses",
            object_literal=obj,
            object_entity_id=object_entity_id,
            object_norm=obj,
            valid_from=valid_from,
            valid_from_precision=TimePrecision.DAY,
            tx_from=tx_from,
            confidence=0.6,
        )
        doc = Document(
            source_id="src", path=claim.claim_id, content_hash=obj, mtime=tx_from, tx_from=tx_from
        )
        chunk = Chunk(ord=0, text=obj, text_hash=obj, start_offset=0, end_offset=len(obj))
        stored_chunk = store.put_document(doc, [chunk]).chunks[0]
        store.insert_claim(
            claim,
            [
                Provenance(
                    claim_id=claim.claim_id,
                    chunk_id=stored_chunk.chunk_id,
                    doc_id=stored_chunk.doc_id,
                    extractor_model="fake",
                    added_at=tx_from,
                )
            ],
        )
        return claim.claim_id

    base = fixed_clock.now()
    t1, t2, t3, t4 = (base + timedelta(hours=h) for h in (1, 2, 3, 4))
    key = ClaimKey(ada.entity_id, "uses")
    resolver = ContradictionResolver(store, PredicateRegistry.load())

    # Canonical-entity claim corroborates an earlier date at t4, so its dated_at becomes t4
    # while its first_seen remains t1.
    canonical = insert_at("acme", Y2023, t1, object_entity_id=acme.entity_id)
    earlier = insert_at(
        "acme", datetime(2018, 1, 1, tzinfo=UTC), t4, object_entity_id=acme.entity_id
    )
    fixed_clock.set(base + timedelta(hours=5))
    resolver.resolve([key])

    # Two claims from an earlier tx window (e.g. brought in by a subject entity merge):
    # one matches ``canonical`` by object_norm, the other by canonical object_entity_id.
    literal = insert_at("acme", Y2019, t2)
    alias = insert_at("acme inc", Y2021, t3, object_entity_id=acme_inc.entity_id)
    ids = [canonical, earlier, literal, alias]

    fixed_clock.advance(timedelta(hours=1))
    resolver.resolve([key])
    after = snapshot(store, ids)

    fixed_clock.advance(timedelta(hours=1))
    assert resolver.resolve([key]) == ResolveReport()
    assert snapshot(store, ids) == after
    assert [c.claim_id for c in store.find_active(key)] == [canonical]


def test_reordered_unknown_winner_becomes_active_after_earlier_tx_claim_arrives(
    store, fixed_clock, ada
):
    """A previously superseded claim that wins after reordering must be reopened as active."""

    def insert_at(obj, valid_from, precision, tx_from):
        claim = Claim(
            subject_id=ada.entity_id,
            predicate="works_at",
            object_literal=obj,
            object_norm=obj,
            valid_from=valid_from,
            valid_from_precision=precision,
            tx_from=tx_from,
            confidence=0.6,
        )
        doc = Document(
            source_id="src", path=claim.claim_id, content_hash=obj, mtime=tx_from, tx_from=tx_from
        )
        chunk = Chunk(ord=0, text=obj, text_hash=obj, start_offset=0, end_offset=len(obj))
        stored_chunk = store.put_document(doc, [chunk]).chunks[0]
        store.insert_claim(
            claim,
            [
                Provenance(
                    claim_id=claim.claim_id,
                    chunk_id=stored_chunk.chunk_id,
                    doc_id=stored_chunk.doc_id,
                    extractor_model="fake",
                    added_at=tx_from,
                )
            ],
        )
        return claim.claim_id

    base = fixed_clock.now()
    t1, t2, t3 = (base + timedelta(hours=h) for h in (1, 2, 3))
    y2025 = datetime(2025, 1, 1, tzinfo=UTC)
    y2026 = datetime(2026, 1, 1, tzinfo=UTC)
    key = ClaimKey(ada.entity_id, "works_at")
    resolver = ContradictionResolver(store, PredicateRegistry.load())

    # First resolve supersedes ``globex`` (unknown date, older mtime) with ``acme`` (known 2025).
    globex = insert_at("globex", Y2023, TimePrecision.UNKNOWN, t2)
    acme = insert_at("acme", y2025, TimePrecision.DAY, t3)
    fixed_clock.set(base + timedelta(hours=4))
    resolver.resolve([key])
    assert store.get_claim(globex).status is ClaimStatus.SUPERSEDED

    # An earlier-tx unknown-date claim (e.g. brought in by a subject entity merge) has a later
    # mtime than ``acme``, placing both unknown claims after ``acme`` with ``globex`` winning
    # on later ``tx_from``.
    initech = insert_at("initech", y2026, TimePrecision.UNKNOWN, t1)
    ids = [globex, acme, initech]

    fixed_clock.advance(timedelta(hours=1))
    resolver.resolve([key])

    active = store.find_active(key)
    assert [c.claim_id for c in active] == [globex]
    assert active[0].valid_to is None
    assert store.get_claim(acme).status is ClaimStatus.SUPERSEDED
    assert store.get_claim(initech).status is ClaimStatus.SUPERSEDED

    after = snapshot(store, ids)
    fixed_clock.advance(timedelta(hours=1))
    assert resolver.resolve([key]) == ResolveReport()
    assert snapshot(store, ids) == after


@pytest.mark.parametrize(
    "stated_end", [None, datetime(2020, 6, 1, tzinfo=UTC)], ids=["open", "closed"]
)
def test_retracting_superseding_claim_reopens_prior_claim_to_stated_end(
    store, add_claim, run, fixed_clock, stated_end
):
    first = add_claim("acme", Y2019, valid_to=stated_end)
    later = add_claim("globex", Y2021)
    run()
    assert store.get_claim(first).status is ClaimStatus.SUPERSEDED

    fixed_clock.advance(timedelta(hours=1))
    store.revise_claim(store.get_claim(later).version_id, {"status": ClaimStatus.RETRACTED})
    run()

    reopened = store.get_claim(first)
    assert reopened.status is ClaimStatus.ACTIVE
    assert reopened.valid_to == stated_end
    assert reopened.cause is None

    after = snapshot(store, [first, later])
    assert run() == ResolveReport()
    assert snapshot(store, [first, later]) == after


def test_rederived_claim_updates_valid_to_when_successor_moves_later(store, fixed_clock, ada):
    """Re-deriving a superseded claim lets its valid_to expand if its old successor moves later."""

    def insert_at(obj, valid_from, precision, tx_from):
        claim = Claim(
            subject_id=ada.entity_id,
            predicate="works_at",
            object_literal=obj,
            object_norm=obj,
            valid_from=valid_from,
            valid_from_precision=precision,
            tx_from=tx_from,
            confidence=0.6,
        )
        doc = Document(
            source_id="src", path=claim.claim_id, content_hash=obj, mtime=tx_from, tx_from=tx_from
        )
        chunk = Chunk(ord=0, text=obj, text_hash=obj, start_offset=0, end_offset=len(obj))
        stored_chunk = store.put_document(doc, [chunk]).chunks[0]
        store.insert_claim(
            claim,
            [
                Provenance(
                    claim_id=claim.claim_id,
                    chunk_id=stored_chunk.chunk_id,
                    doc_id=stored_chunk.doc_id,
                    extractor_model="fake",
                    added_at=tx_from,
                )
            ],
        )
        return claim.claim_id

    base = fixed_clock.now()
    t1, t2, t3 = (base + timedelta(hours=h) for h in (1, 2, 3))
    y2025 = datetime(2025, 1, 1, tzinfo=UTC)
    key = ClaimKey(ada.entity_id, "works_at")
    resolver = ContradictionResolver(store, PredicateRegistry.load())

    # Initially ``acme`` (2019) is closed at 2021 by ``globex`` (unknown, mtime 2021).
    acme = insert_at("acme", Y2019, TimePrecision.DAY, t2)
    globex = insert_at("globex", Y2021, TimePrecision.UNKNOWN, t3)
    fixed_clock.set(base + timedelta(hours=4))
    resolver.resolve([key])
    assert store.get_claim(acme).valid_to == Y2021

    # An earlier-tx unknown-date claim with mtime 2025 moves both unknown claims to 2025,
    # so ``acme`` should now close at 2025 (its new successor ``initech``), not stay pinned at 2021.
    initech = insert_at("initech", y2025, TimePrecision.UNKNOWN, t1)
    ids = [acme, globex, initech]
    fixed_clock.advance(timedelta(hours=1))
    resolver.resolve([key])

    closed_acme = store.get_claim(acme)
    assert closed_acme.status is ClaimStatus.SUPERSEDED
    assert closed_acme.valid_to == y2025
    assert closed_acme.cause == f"contradiction:{initech}"
    assert [c.claim_id for c in store.find_active(key)] == [globex]

    after = snapshot(store, ids)
    fixed_clock.advance(timedelta(hours=1))
    assert resolver.resolve([key]) == ResolveReport()
    assert snapshot(store, ids) == after
