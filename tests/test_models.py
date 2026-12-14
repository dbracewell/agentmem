from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import BaseModel, ValidationError

from agentmem import models

NAIVE = datetime(2025, 1, 1)
AWARE = datetime(2025, 1, 1, tzinfo=UTC)

ALL_MODELS = [
    value
    for value in vars(models).values()
    if isinstance(value, type) and issubclass(value, models.Model) and value is not models.Model
]


def datetime_fields():
    for model in ALL_MODELS:
        for name, field in model.model_fields.items():
            if "datetime" in str(field).lower():
                yield pytest.param(model, name, id=f"{model.__name__}.{name}")


@pytest.mark.parametrize(("model", "name"), list(datetime_fields()))
def test_every_datetime_field_rejects_naive_values(model: type[BaseModel], name: str):
    for value in (NAIVE, "2025-01-01T00:00:00", "2025-01-01"):
        with pytest.raises(ValidationError) as caught:
            model.model_validate({name: value})
        errors = {error["loc"]: error["type"] for error in caught.value.errors()}
        assert errors[(name,)] == "timezone_aware"


def test_datetime_fields_were_discovered():
    found = {param.id for param in datetime_fields()}
    assert {"Claim.valid_from", "Claim.valid_to", "Document.mtime", "ClaimView.tx_to"} <= found
    assert len(found) >= 25


def make_claim(**changes):
    fields = {
        "subject_id": "ent_a",
        "predicate": "lives_in",
        "object_literal": "Paris",
        "object_norm": "paris",
        "valid_from": AWARE,
        "tx_from": AWARE,
        "confidence": 0.8,
    }
    return models.Claim(**(fields | changes))


def test_datetimes_are_converted_to_utc():
    local = datetime(2025, 1, 1, 2, tzinfo=timezone(timedelta(hours=2)))
    claim = make_claim(valid_from=local)
    assert claim.valid_from == AWARE
    assert claim.valid_from.utcoffset() == timedelta(0)


def test_assignment_is_validated():
    claim = make_claim()
    with pytest.raises(ValidationError):
        claim.valid_to = NAIVE


@pytest.mark.parametrize(
    "changes",
    [
        {"object_literal": None},
        {"confidence": 1.1},
        {"ref_count": -1},
        {"valid_to": AWARE - timedelta(days=1)},
        {"tx_to": AWARE - timedelta(days=1)},
        {"status": "gone"},
        {"unknown": 1},
    ],
)
def test_invalid_claims_are_rejected(changes):
    with pytest.raises(ValidationError):
        make_claim(**changes)


def test_claim_defaults_and_ids():
    claim = make_claim()
    assert claim.claim_id.startswith("clm_")
    assert claim.version_id.startswith("ver_")
    assert claim.status == "active"
    assert claim.ref_count == 1


def test_entity_is_its_own_canonical_unless_merged():
    fields = {"name": "A", "norm_name": "a", "type": "person"}
    fields |= {"created_at": AWARE, "updated_at": AWARE}
    entity = models.Entity(**fields)
    assert entity.canonical_id == entity.entity_id
    assert models.Entity(canonical_id="ent_other", **fields).canonical_id == "ent_other"
    entity.name = "B"
    assert entity.canonical_id == entity.entity_id


def test_chunk_can_be_built_before_it_is_stored():
    chunk = models.Chunk(ord=0, text="hi", text_hash="h", start_offset=0, end_offset=2)
    assert chunk.doc_id is None
    assert chunk.tx_from is None


def test_search_result_round_trips_through_json():
    view = models.ClaimView(
        claim_id="clm_1",
        version_id="ver_1",
        subject_id="ent_1",
        subject="Ada",
        predicate="lives_in",
        object="Paris",
        valid_from=AWARE,
        tx_from=AWARE,
        status="active",
        confidence=1,
        provenance=[models.ProvenanceView(path="a.md", chunk_id="chk_1")],
    )
    result = models.SearchResult(query_type="factual", claims=[view])
    assert models.SearchResult.model_validate_json(result.model_dump_json()) == result


def test_claim_accepts_entity_object_without_literal():
    claim = make_claim(object_literal=None, object_entity_id="ent_b")
    assert claim.object_entity_id == "ent_b"
    assert claim.object_literal is None


def test_interval_and_offset_order_validators():
    earlier = AWARE - timedelta(seconds=1)
    with pytest.raises(ValidationError):
        models.Document(
            source_id="src_1",
            path="a.md",
            content_hash="h",
            mtime=AWARE,
            tx_from=AWARE,
            tx_to=earlier,
        )
    with pytest.raises(ValidationError):
        models.Chunk(ord=0, text="hi", text_hash="h", start_offset=5, end_offset=2)
    with pytest.raises(ValidationError):
        models.Chunk(
            ord=0,
            text="hi",
            text_hash="h",
            start_offset=0,
            end_offset=2,
            tx_from=AWARE,
            tx_to=earlier,
        )
    with pytest.raises(ValidationError):
        models.Chunk(ord=0, text="hi", text_hash="h", start_offset=0, end_offset=2, page=0)
    with pytest.raises(ValidationError):
        models.Provenance(
            claim_id="clm_1",
            chunk_id="chk_1",
            doc_id="doc_1",
            start_offset=10,
            end_offset=5,
            extractor_model="m",
            added_at=AWARE,
        )
    with pytest.raises(ValidationError):
        models.PageSpan(page=0, start_offset=0, end_offset=1)
    with pytest.raises(ValidationError):
        models.PageSpan(page=1, start_offset=5, end_offset=1)
    with pytest.raises(ValidationError):
        models.MergeRecord(
            winner_id="ent_1",
            loser_ids=[],
            reason="dup",
            score=0.95,
            created_at=AWARE,
        )


def test_all_models_forbid_extra_fields():
    assert models.GraphStats().model_config["extra"] == "forbid"
    for model in ALL_MODELS:
        assert model.model_config.get("extra") == "forbid", model.__name__


def test_claim_rejects_nan_inf_and_negative_confidence():
    for bad in (float("nan"), float("inf"), -0.01):
        with pytest.raises(ValidationError):
            make_claim(confidence=bad)


def test_claim_assignment_enforces_cross_field_invariants():
    claim = make_claim()
    with pytest.raises(ValidationError):
        claim.object_literal = None
    with pytest.raises(ValidationError):
        claim.valid_to = AWARE - timedelta(seconds=1)


def test_domain_and_result_models_construct_and_round_trip():
    src = models.Source(root_path="/notes", kind="markdown", added_at=AWARE)
    assert src.source_id.startswith("src_")
    alias = models.EntityAlias(entity_id="ent_1", alias="Ada", norm_alias="ada", added_at=AWARE)
    assert alias.source is models.AliasSource.EXTRACTED
    link = models.ClaimLink(
        from_claim_id="clm_1",
        to_claim_id="clm_2",
        kind="SUPERSEDED_BY",
        tx_from=AWARE,
    )
    assert link.kind is models.LinkKind.SUPERSEDED_BY
    community = models.Community(
        member_ids=["ent_1"],
        summary="summary",
        summary_model="qwen",
        member_hash="abc",
        updated_at=AWARE,
    )
    assert community.community_id.startswith("com_")
    run = models.GardenerRun(job="dedup", started_at=AWARE)
    report = models.GardenerReport(runs=[run])
    assert models.GardenerReport.model_validate_json(report.model_dump_json()) == report
    log_entry = models.IngestLogEntry(path="a.md", event="ingest", status="ok", at=AWARE)
    assert log_entry.id.startswith("log_")
    loaded = models.LoadedFile(
        path="a.pdf",
        kind="pdf",
        text="hello",
        mtime=AWARE,
        pages=[models.PageSpan(page=1, start_offset=0, end_offset=5)],
    )
    assert models.LoadedFile.model_validate_json(loaded.model_dump_json()) == loaded
    ingest_report = models.IngestReport(
        files_ingested=1,
        errors=[models.IngestError(path="b.md", message="boom")],
    )
    assert ingest_report.files_ingested == 1
    obs = models.ObservationResult(observation_id="obs_1", claims_added=2)
    assert obs.claims_added == 2
    timeline = models.Timeline(subject="Ada", canonical_name="Ada Lovelace", aliases=["Ada"])
    assert models.Timeline.model_validate_json(timeline.model_dump_json()) == timeline
