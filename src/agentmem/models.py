"""Domain, loaded-file and result models.

Every datetime must be timezone-aware; it is converted to UTC on validation.
Unknown fields are rejected.
"""

from datetime import UTC
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Self

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from agentmem.ids import new_id

UtcDatetime = Annotated[AwareDatetime, AfterValidator(lambda value: value.astimezone(UTC))]
Confidence = Annotated[float, Field(ge=0.0, le=1.0)]
Count = Annotated[int, Field(ge=0)]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


def _check_order(start: Any, end: Any, names: str) -> None:
    if start is not None and end is not None and end < start:
        raise ValueError(f"{names}: the end must not be before the start")


# --- Enumerations -----------------------------------------------------------


class SourceKind(StrEnum):
    MARKDOWN = "markdown"
    PDF = "pdf"
    CODE = "code"
    TEXT = "text"
    OBSERVATION = "observation"


class ClaimStatus(StrEnum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    ARCHIVED = "archived"
    RETRACTED = "retracted"


class TimePrecision(StrEnum):
    INSTANT = "instant"
    DAY = "day"
    MONTH = "month"
    YEAR = "year"
    UNKNOWN = "unknown"


class LinkKind(StrEnum):
    SUPERSEDED_BY = "SUPERSEDED_BY"
    CORROBORATED_BY = "CORROBORATED_BY"


class AliasSource(StrEnum):
    EXTRACTED = "extracted"
    MERGE = "merge"


class QueryType(StrEnum):
    FACTUAL = "factual"
    TEMPORAL = "temporal"
    GLOBAL = "global"
    HYBRID = "hybrid"


# --- Stored records ---------------------------------------------------------


class Source(Model):
    source_id: str = Field(default_factory=lambda: new_id("src"))
    root_path: str
    kind: SourceKind
    added_at: UtcDatetime


class Document(Model):
    """One version of a file; the current version has ``tx_to=None``."""

    doc_id: str = Field(default_factory=lambda: new_id("doc"))
    source_id: str
    path: str
    content_hash: str
    mtime: UtcDatetime
    tx_from: UtcDatetime
    tx_to: UtcDatetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        _check_order(self.tx_from, self.tx_to, "tx_from/tx_to")
        return self


class Chunk(Model):
    """A piece of a document. ``doc_id`` and ``tx_from`` are set when it is stored."""

    chunk_id: str = Field(default_factory=lambda: new_id("chk"))
    doc_id: str | None = None
    ord: Count
    text: str
    text_hash: str
    start_offset: Count
    end_offset: Count
    page: Annotated[int, Field(ge=1)] | None = None
    heading: str | None = None
    embedding: list[float] | None = None
    tx_from: UtcDatetime | None = None
    tx_to: UtcDatetime | None = None

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        _check_order(self.start_offset, self.end_offset, "start_offset/end_offset")
        _check_order(self.tx_from, self.tx_to, "tx_from/tx_to")
        return self


class Entity(Model):
    """A graph node. ``canonical_id`` equals ``entity_id`` unless it was merged."""

    entity_id: str = Field(default_factory=lambda: new_id("ent"))
    name: str
    norm_name: str
    type: str
    embedding: list[float] | None = None
    canonical_id: str = ""
    merged_into: str | None = None
    created_at: UtcDatetime
    updated_at: UtcDatetime

    @model_validator(mode="after")
    def _default_canonical_id(self) -> Self:
        if not self.canonical_id:
            # Plain assignment would re-run this validator under validate_assignment.
            self.__dict__["canonical_id"] = self.entity_id
        return self


class EntityAlias(Model):
    entity_id: str
    alias: str
    norm_alias: str
    source: AliasSource = AliasSource.EXTRACTED
    added_at: UtcDatetime


class Claim(Model):
    """One immutable version row of a claim (ADR-0002).

    ``claim_id`` is stable across versions; ``version_id`` identifies this row.
    """

    version_id: str = Field(default_factory=lambda: new_id("ver"))
    claim_id: str = Field(default_factory=lambda: new_id("clm"))
    subject_id: str
    predicate: str
    object_entity_id: str | None = None
    object_literal: str | None = None
    object_norm: str
    valid_from: UtcDatetime
    valid_from_precision: TimePrecision = TimePrecision.UNKNOWN
    valid_to: UtcDatetime | None = None
    tx_from: UtcDatetime
    tx_to: UtcDatetime | None = None
    status: ClaimStatus = ClaimStatus.ACTIVE
    confidence: Confidence
    ref_count: Count = 1
    last_referenced_at: UtcDatetime | None = None
    needs_review: bool = False
    consolidated: bool = False
    cause: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.object_entity_id is None and self.object_literal is None:
            raise ValueError("a claim needs object_entity_id or object_literal")
        _check_order(self.valid_from, self.valid_to, "valid_from/valid_to")
        _check_order(self.tx_from, self.tx_to, "tx_from/tx_to")
        return self


class ClaimLink(Model):
    from_claim_id: str
    to_claim_id: str
    kind: LinkKind
    tx_from: UtcDatetime


class Provenance(Model):
    claim_id: str
    chunk_id: str
    doc_id: str
    start_offset: Count | None = None
    end_offset: Count | None = None
    quote: str | None = None
    extractor_model: str
    added_at: UtcDatetime
    live: bool = True

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        _check_order(self.start_offset, self.end_offset, "start_offset/end_offset")
        return self


class MergeRecord(Model):
    merge_id: str = Field(default_factory=lambda: new_id("mrg"))
    winner_id: str
    loser_ids: list[str] = Field(min_length=1)
    reason: str
    score: float
    created_at: UtcDatetime
    undone_at: UtcDatetime | None = None


class Community(Model):
    community_id: str = Field(default_factory=lambda: new_id("com"))
    level: Count = 0
    member_ids: list[str]
    summary: str
    summary_model: str
    member_hash: str
    embedding: list[float] | None = None
    updated_at: UtcDatetime


class GardenerRun(Model):
    run_id: str = Field(default_factory=lambda: new_id("grd"))
    job: str
    started_at: UtcDatetime
    finished_at: UtcDatetime | None = None
    stats: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class IngestLogEntry(Model):
    id: str = Field(default_factory=lambda: new_id("log"))
    path: str
    event: str
    status: str
    detail: str = ""
    at: UtcDatetime


# --- Loaded files -----------------------------------------------------------


class PageSpan(Model):
    """Where one PDF page sits in ``LoadedFile.text``."""

    page: Annotated[int, Field(ge=1)]
    start_offset: Count
    end_offset: Count

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        _check_order(self.start_offset, self.end_offset, "start_offset/end_offset")
        return self


class LoadedFile(Model):
    """A source file read into text, before chunking."""

    path: Path
    kind: SourceKind
    text: str
    mtime: UtcDatetime
    pages: list[PageSpan] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


# --- Reports ----------------------------------------------------------------


class IngestError(Model):
    path: str
    message: str


class IngestReport(Model):
    """What one ingest or delete call did."""

    files_ingested: Count = 0
    files_unchanged: Count = 0
    files_deleted: Count = 0
    files_skipped: Count = 0
    chunks_added: Count = 0
    chunks_reused: Count = 0
    claims_added: Count = 0
    claims_superseded: Count = 0
    claims_retracted: Count = 0
    claims_rejected: Count = 0
    entities_created: Count = 0
    errors: list[IngestError] = Field(default_factory=list)


class ObservationResult(Model):
    observation_id: str
    claims_added: Count = 0
    claims_superseded: Count = 0
    entities_created: Count = 0


class GardenerReport(Model):
    runs: list[GardenerRun] = Field(default_factory=list)


class GraphStats(Model):
    """Graph size. ``entities`` counts canonical nodes; ``claims`` counts current logical claims."""

    documents: Count = 0
    chunks: Count = 0
    entities: Count = 0
    merged_entities: Count = 0
    claims: Count = 0
    active_claims: Count = 0
    claim_versions: Count = 0
    communities: Count = 0


# --- Query results ----------------------------------------------------------


class ProvenanceView(Model):
    path: str
    chunk_id: str
    quote: str | None = None


class ClaimView(Model):
    """A claim with entity ids resolved to names."""

    claim_id: str
    version_id: str
    subject_id: str
    subject: str
    predicate: str
    object_entity_id: str | None = None
    object: str
    valid_from: UtcDatetime
    valid_from_precision: TimePrecision = TimePrecision.UNKNOWN
    valid_to: UtcDatetime | None = None
    tx_from: UtcDatetime
    tx_to: UtcDatetime | None = None
    status: ClaimStatus
    confidence: Confidence
    needs_review: bool = False
    superseded_by: str | None = None
    provenance: list[ProvenanceView] = Field(default_factory=list)
    score: float | None = None


class EntityView(Model):
    entity_id: str
    name: str
    type: str
    aliases: list[str] = Field(default_factory=list)
    score: float | None = None


class Snippet(Model):
    path: str
    chunk_id: str | None = None
    text: str
    score: float


class SourcePassage(Model):
    """A source chunk shown to the answer step when claims are not enough (ADR-0012)."""

    chunk_id: str
    path: str
    at: UtcDatetime | None = None
    """When the document version was written or observed (``Document.mtime``)."""
    text: str
    score: float


class CommunitySummary(Model):
    community_id: str
    summary: str
    score: float


class SearchResult(Model):
    query_type: QueryType = QueryType.HYBRID
    claims: list[ClaimView] = Field(default_factory=list)
    entities: list[EntityView] = Field(default_factory=list)
    snippets: list[Snippet] = Field(default_factory=list)
    communities: list[CommunitySummary] = Field(default_factory=list)
    route: str = "hybrid"
    """The route that produced the result: ``factual`` (hybrid retrieval), ``temporal`` (as-of and
    timeline lookups), ``global`` (community summaries) or ``hybrid`` (the unrouted retrieval,
    also the fallback when ``fell_back``)."""
    fell_back: bool = False
    """True when the route of ``query_type`` found nothing and hybrid retrieval answered."""
    answer: str | None = None
    """A synthesized answer; ``None`` unless a synthesis model is configured."""
    cited_claim_ids: list[str] = Field(default_factory=list)
    source_fallback: bool = False
    """True when the final answer was made with source passages (ADR-0012)."""
    best_claim_score: float | None = None
    """Max cosine of the query with the retrieved claim statements; ``None`` without claims."""
    cited_passages: list[SourcePassage] = Field(default_factory=list)
    synthesis_failed: bool = False
    """True when an answer call failed or its reply was unusable, not when there was no evidence.
    ``answer`` may still hold the claims-only answer of an earlier call."""


class Timeline(Model):
    """History of a subject, ``entries`` ordered by ``valid_from``."""

    subject: str
    canonical_name: str | None = None
    aliases: list[str] = Field(default_factory=list)
    predicate: str | None = None
    entries: list[ClaimView] = Field(default_factory=list)
