from datetime import UTC, datetime, timedelta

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
            valid_from_precision=TimePrecision.DAY if valid_from else TimePrecision.UNKNOWN,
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
