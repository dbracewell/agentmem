"""The persistence interface (architecture §4.4). Implementations live next to it.

Later stories add methods to ``Store``; existing signatures do not change.
"""

from collections.abc import Iterator, Mapping, Sequence
from contextlib import AbstractContextManager
from datetime import datetime
from typing import Any, NamedTuple, Protocol

from agentmem.config import RunManifest
from agentmem.models import (
    Chunk,
    Claim,
    ClaimLink,
    Community,
    Document,
    Entity,
    EntityAlias,
    GardenerRun,
    GraphStats,
    IngestLogEntry,
    LinkKind,
    MergeRecord,
    Model,
    Provenance,
    Source,
)


class StoreError(RuntimeError):
    """The store could not be opened or an operation on it failed."""


class EmbeddingMismatchError(StoreError):
    """The database was built with a different embedding model or dimension."""


class DocumentWrite(Model):
    """What ``put_document`` stored."""

    document: Document
    chunks: list[Chunk]
    previous_doc_id: str | None = None
    carried: dict[str, str] = {}
    """``new chunk_id -> previous chunk_id`` for chunks whose ``text_hash`` did not change."""


class ClaimKey(NamedTuple):
    """What claims can conflict on. ``subject_id`` stands for every entity merged with it."""

    subject_id: str
    predicate: str


class ChunkHit(NamedTuple):
    """A chunk found by vector search; ``score`` is its cosine similarity to the query."""

    chunk: Chunk
    score: float


class EntityHit(NamedTuple):
    """A canonical entity found by vector search; ``score`` is that of its closest member."""

    entity: Entity
    score: float


class CommunityHit(NamedTuple):
    """A community found by vector search; ``score`` is its cosine similarity to the query."""

    community: Community
    score: float


class EntityName(NamedTuple):
    """A normalized name or alias, with the canonical entity it stands for and that one's type."""

    canonical_id: str
    type: str
    norm_name: str


class TimelineEntry(NamedTuple):
    """One claim in a timeline, with the ``SUPERSEDED_BY`` links that lead away from it."""

    claim: Claim
    superseded_by: tuple[ClaimLink, ...] = ()


class Store(Protocol):
    """The only persistence API. Writes are safe to call from several threads."""

    def close(self) -> None: ...

    def transaction(self) -> AbstractContextManager[object]:
        """Make the writes of this thread inside the block atomic; other writers wait."""
        ...

    # --- meta ----------------------------------------------------------------

    def get_meta(self, key: str) -> str | None: ...

    def set_meta(self, key: str, value: str) -> None:
        """Set a value. Keys that describe the schema and embeddings are read-only."""
        ...

    # --- sources -------------------------------------------------------------

    def add_source(self, source: Source) -> None: ...

    def get_source(self, source_id: str) -> Source | None: ...

    def list_sources(self) -> list[Source]: ...

    # --- documents and chunks ------------------------------------------------

    def put_document(self, document: Document, chunks: Sequence[Chunk]) -> DocumentWrite:
        """Store a new version of ``document.path``.

        The current version and its chunks, if any, are closed at ``document.tx_from``.
        A chunk without an embedding takes the one of an unchanged previous chunk.
        """
        ...

    def close_document(self, path: str) -> Document | None:
        """Close the current version of ``path`` and its chunks (the file was deleted).

        Return the closed version, or ``None`` if there is no current one.
        """
        ...

    def get_document(self, doc_id: str) -> Document | None: ...

    def get_current_document(self, path: str) -> Document | None: ...

    def list_current_documents(self, source_id: str | None = None) -> list[Document]: ...

    def document_history(self, path: str) -> list[Document]:
        """All versions of ``path``, oldest first."""
        ...

    def get_chunk(self, chunk_id: str) -> Chunk | None: ...

    def get_chunks(self, doc_id: str) -> list[Chunk]:
        """The chunks of one document version, current or closed, ordered by ``ord``."""
        ...

    # --- entities and aliases ------------------------------------------------

    def add_entity(self, entity: Entity) -> Entity:
        """Store a new entity and return it as stored.

        ``norm_name`` is passed through ``normalize_name``, and a ``canonical_id`` naming
        another (existing) entity is flattened to that entity's canonical one.
        """
        ...

    def get_entity(self, entity_id: str) -> Entity | None:
        """This entity's own row, whether or not it was merged into another."""
        ...

    def get_canonical_entity(self, entity_id: str) -> Entity | None:
        """The entity that ``entity_id`` is read as, through ``canonical_id``."""
        ...

    def list_entity_members(self, entity_id: str) -> list[Entity]:
        """All entities sharing the ``canonical_id`` of ``entity_id``, itself included."""
        ...

    def find_entities(self, name: str, *, type: str | None = None) -> list[Entity]:
        """Canonical entities with a member whose name or alias matches ``name``.

        Both sides are compared in normalized form. ``type`` filters the canonical entity.
        """
        ...

    def list_entity_names(self) -> list[EntityName]:
        """Every name and alias of every entity, the oldest canonical entity first."""
        ...

    def add_alias(self, alias: EntityAlias) -> None:
        """Add an alias. One whose normalized form the entity already has is ignored."""
        ...

    def remove_merge_alias(self, entity_id: str, norm_alias: str) -> bool:
        """Delete this entity's alias whose source is ``merge`` (an undo); keep any other.

        Return whether a row was deleted.
        """
        ...

    def list_aliases(self, entity_id: str) -> list[EntityAlias]:
        """Aliases of all entities sharing the ``canonical_id`` of ``entity_id``."""
        ...

    # --- claims --------------------------------------------------------------
    # Claim rows are immutable versions (ADR-0002): only ``tx_to`` is ever updated.

    def insert_claim(self, claim: Claim, provenance: Sequence[Provenance] = ()) -> None:
        """Store an open version of a claim that has no open version, with its provenance."""
        ...

    def close_version(self, version_id: str) -> Claim:
        """Set ``tx_to`` of a current version to now and return the closed row."""
        ...

    def revise_claim(self, version_id: str, changes: Mapping[str, Any]) -> Claim:
        """Change a claim: close ``version_id`` and insert its successor atomically.

        The successor has the same ``claim_id`` and the values of the old row updated with
        ``changes``, except that ``consolidated`` is false unless given. Raise ``StoreError``
        if ``version_id`` is not current, so that a concurrent change is not overwritten.
        """
        ...

    def get_claim(self, claim_id: str) -> Claim | None:
        """The current version (``tx_to`` is ``None``) of a claim."""
        ...

    def get_claim_version(self, version_id: str) -> Claim | None: ...

    def claim_history(self, claim_id: str) -> list[Claim]:
        """All versions of a claim, oldest first."""
        ...

    def list_claims(
        self, entity_id: str, *, predicate: str | None = None, include_history: bool = False
    ) -> list[Claim]:
        """Claims whose subject shares the ``canonical_id`` of ``entity_id``.

        Current versions of any status, or every version with ``include_history``,
        ordered by ``valid_from``.
        """
        ...

    def list_active_claims(
        self, *, after: str | None = None, limit: int | None = None
    ) -> list[Claim]:
        """Current ``active`` versions ordered by ``version_id``, those after ``after`` only."""
        ...

    def list_current_claims(self) -> list[Claim]:
        """Every current transaction version (``tx_to`` is ``None``), of any status."""
        ...

    def iter_current_chunks(self) -> Iterator[Chunk]:
        """Chunks of current documents only, in path and chunk order; embeddings are left out."""
        ...

    def find_active(self, key: ClaimKey) -> list[Claim]:
        """The claims of ``key`` in the current state: open, valid now and ``active``."""
        ...

    def list_unconsolidated_keys(self, *, limit: int | None = None) -> list[ClaimKey]:
        """Keys (with canonical subjects) of unconsolidated current claims, oldest first."""
        ...

    def mark_consolidated(self, version_ids: Sequence[str]) -> list[Claim]:
        """Give each of these versions a consolidated successor and return the successors.

        Versions that are no longer current or are already consolidated are skipped.
        """
        ...

    # --- bitemporal queries (architecture §3) --------------------------------
    # All cover the entities merged with ``entity_id``, order by ``valid_from`` and return
    # nothing for an unknown entity. ``known_at`` asks what was believed at that transaction
    # time instead of now. Times must be timezone-aware, or ``StoreError`` is raised.

    def query_current(
        self, entity_id: str, *, predicate: str | None = None, known_at: datetime | None = None
    ) -> list[Claim]:
        """The current state: ``active`` claims with no ``valid_to``."""
        ...

    def query_as_of(
        self,
        entity_id: str,
        valid_at: datetime,
        *,
        predicate: str | None = None,
        known_at: datetime | None = None,
    ) -> list[Claim]:
        """The claims, ``active`` or ``superseded``, that were valid at ``valid_at``."""
        ...

    def query_timeline(
        self, entity_id: str, *, predicate: str | None = None
    ) -> list[TimelineEntry]:
        """Every claim as now known, of any status, with its ``SUPERSEDED_BY`` links."""
        ...

    # --- provenance and links ------------------------------------------------

    def add_provenance(self, provenance: Provenance) -> None:
        """Record where a claim came from. An identical live record is not repeated."""
        ...

    def get_provenance(self, claim_id: str, *, live_only: bool = False) -> list[Provenance]: ...

    def get_chunk_provenance(self, chunk_id: str, *, live_only: bool = False) -> list[Provenance]:
        """Provenance records that point at one chunk."""
        ...

    def retire_provenance(self, doc_id: str) -> list[str]:
        """Mark the provenance of a document version not live; return the claims affected."""
        ...

    def list_unsupported_claims(self) -> list[Claim]:
        """Current claims, not yet retracted, that have no live provenance."""
        ...

    def add_claim_link(self, link: ClaimLink) -> None:
        """Link two stored claims. An existing link of the same kind is not repeated."""
        ...

    def get_claim_links(self, claim_id: str, *, kind: LinkKind | None = None) -> list[ClaimLink]:
        """Links from or to ``claim_id``."""
        ...

    # --- vector search -------------------------------------------------------
    # A query vector needs the store's embedding dimension and finite values, or ``StoreError``
    # is raised. A zero vector is similar to nothing, so it finds nothing, and rows without a
    # usable embedding are never returned. A negative ``k`` raises ``ValueError``.

    def search_chunks(
        self, vec: Sequence[float], k: int, *, include_history: bool = False
    ) -> list[ChunkHit]:
        """The ``k`` chunks most similar to ``vec``, best first.

        Only current chunks (``tx_to`` is ``None``) unless ``include_history``.
        """
        ...

    def search_entities(self, vec: Sequence[float], k: int) -> list[EntityHit]:
        """The ``k`` canonical entities most similar to ``vec``, best first.

        Each appears once, scored by the closest embedding among the entities merged with it.
        """
        ...

    # --- statistics ----------------------------------------------------------

    def graph_stats(self) -> GraphStats:
        """Current documents, chunks and claims, all entities and claim versions."""
        ...

    # --- logs and runs -------------------------------------------------------

    def log_ingest(self, entry: IngestLogEntry) -> None: ...

    def list_ingest_log(
        self, path: str | None = None, *, limit: int | None = None
    ) -> list[IngestLogEntry]:
        """Log entries, newest first."""
        ...

    def save_gardener_run(self, run: GardenerRun) -> None:
        """Insert the run, or update it if its ``run_id`` is already stored."""
        ...

    def list_gardener_runs(
        self, job: str | None = None, *, limit: int | None = None
    ) -> list[GardenerRun]:
        """Gardener runs, newest first."""
        ...

    def add_run(self, manifest: RunManifest) -> None: ...

    def get_run(self, run_id: str) -> RunManifest | None: ...

    def insert_run_manifest(self, manifest: RunManifest) -> None:
        """Record which configuration and flags a run used; same as ``add_run``.

        A ``run_id`` that is already stored raises ``StoreError``.
        """
        ...

    def list_runs(self, *, limit: int | None = None) -> list[RunManifest]:
        """Run manifests, newest first."""
        ...

    def start_run(self, job: str) -> GardenerRun:
        """Store and return a new Gardener run of ``job`` that started now and is unfinished."""
        ...

    def finish_run(
        self, run_id: str, stats: Mapping[str, Any] | None = None, error: str | None = None
    ) -> GardenerRun:
        """Set ``finished_at`` to now, store ``stats`` and ``error``, and return the run.

        Raise ``StoreError`` for an unknown or already finished run.
        """
        ...

    # --- merges (ADR-0002) ---------------------------------------------------

    def insert_merge(self, merge: MergeRecord) -> None:
        """Record a merge. It does not change any entity; see ``set_canonical``."""
        ...

    def get_merge(self, merge_id: str) -> MergeRecord | None:
        """The merge with this id, undone or not, or ``None``."""
        ...

    def list_merges(
        self, *, include_undone: bool = True, limit: int | None = None
    ) -> list[MergeRecord]:
        """Merges, newest first; without ``include_undone`` only those not undone."""
        ...

    def mark_merge_undone(self, merge_id: str) -> MergeRecord:
        """Set ``undone_at`` to now and return the merge.

        Raise ``StoreError`` for an unknown or already undone merge.
        """
        ...

    def set_canonical(self, entity_id: str, canonical_id: str) -> list[Entity]:
        """Point ``entity_id`` and everything merged into it at the entity ``canonical_id`` is.

        ``canonical_id`` is flattened to its own canonical entity, so chains never form;
        ``entity_id`` gets ``merged_into`` set. Merging a group into one of its own members
        raises ``StoreError``. If ``canonical_id`` is ``entity_id`` itself, only that entity is
        restored to be its own canonical entity (an undo) and ``merged_into`` is cleared.
        Claims are never touched. Return the entities whose row changed.
        """
        ...

    # --- communities ---------------------------------------------------------

    def upsert_community(self, community: Community) -> None:
        """Insert the community, or replace it if its ``community_id`` is already stored."""
        ...

    def delete_community(self, community_id: str) -> bool:
        """Delete the community; True if a row was removed, False if it was not stored."""
        ...

    def list_communities(self, *, level: int | None = None) -> list[Community]:
        """Communities (of one ``level`` if given) by level and ``community_id``."""
        ...

    def search_communities(
        self, vec: Sequence[float], k: int, *, level: int | None = None
    ) -> list[CommunityHit]:
        """The ``k`` communities whose embedding is most similar to ``vec``, best first.

        The same rules as for ``search_chunks`` apply to ``vec`` and ``k``.
        """
        ...

    # --- ablation only -------------------------------------------------------

    def overwrite_claim_in_place(self, version_id: str, changes: Mapping[str, Any]) -> Claim:
        """UPDATE a claim version's content in place, losing the old value.

        ABLATION ONLY: this is the one destructive write, used by ``--overwrite-only`` (F-12).
        Every other writer adds or closes versions (ADR-0002). The keys ``version_id``,
        ``claim_id``, ``tx_from`` and ``tx_to`` cannot change. Return the updated row.
        """
        ...
