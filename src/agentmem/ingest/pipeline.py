"""Incremental ingestion of one file at a time (architecture §2, §3).

A changed file gets a new document version. Chunks whose text did not change are carried over with
their embedding and provenance; only the others are embedded and handed to the extraction step.
Claims left without live provenance get a ``retracted`` version. Failures are written to
``ingest_log`` and reported, never raised, so one bad file does not stop the others.

Chunks still to be extracted are remembered in the store's ``meta`` table, so a chunk whose
extraction failed (or was interrupted) is tried again the next time its file is ingested.
"""

import json
import logging
import os
import threading
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime
from pathlib import Path

from agentmem.clock import Clock, SystemClock
from agentmem.config import IngestSettings, SourceConfig
from agentmem.embed.base import Embedder
from agentmem.extract.context import SourceContext
from agentmem.extract.extractor import ClaimExtractor
from agentmem.extract.predicates import PredicateRegistry
from agentmem.extract.resolver import EntityResolver
from agentmem.extract.schema import ExtractedClaim
from agentmem.extract.temporal_anchor import parse_temporal_anchor
from agentmem.ingest.chunking import chunk_file
from agentmem.ingest.hashing import text_hash
from agentmem.ingest.loaders import LoadError, detect_kind, load_file
from agentmem.ingest.project import project_for_root
from agentmem.models import (
    Chunk,
    Claim,
    ClaimStatus,
    Document,
    IngestError,
    IngestLogEntry,
    IngestReport,
    LoadedFile,
    Provenance,
    Source,
)
from agentmem.names import normalize_name
from agentmem.store.base import Store

logger = logging.getLogger(__name__)

ExtractStep = Callable[[Document, Chunk], IngestReport | None]
"""Turn one stored chunk into claims.

The step writes the claims and their provenance itself. It may return an ``IngestReport`` with the
``claims_*`` and ``entities_created`` counts, and ``errors`` for output it rejected for good. It
raises to have the chunk tried again at the next ingest of the file.
"""

_PENDING_KEY = "extract_pending:"
_MAX_DETAIL_CHARS = 500


class ExtractionFailed(RuntimeError):
    """The extraction model failed for a chunk; the chunk stays pending."""


def no_extraction(document: Document, chunk: Chunk) -> None:
    """The default extraction step: do nothing."""


class ClaimExtractionStep:
    """The extraction step: ask the model for claims, resolve entities, write claims.

    Claims are written with provenance (the chunk, the quote and its offsets within the chunk text,
    and the extractor model). A claim already stated in the store (same subject, predicate and
    object) only gets another provenance record. Claims that fail validation are reported in
    ``IngestReport.errors`` and ``claims_rejected``; a failed model call raises, so the chunk is
    tried again at the next ingest of its file.
    """

    def __init__(
        self,
        store: Store,
        extractor: ClaimExtractor,
        resolver: EntityResolver,
        predicates: PredicateRegistry,
        *,
        clock: Clock | None = None,
        sources: Sequence[SourceConfig] = (),
    ) -> None:
        self._store = store
        self._extractor = extractor
        self._resolver = resolver
        self._predicates = predicates
        self._clock = clock or SystemClock()
        self._sources = list(sources)
        self._project_cache: dict[str, str | None] = {}

    def _context(self, document: Document) -> SourceContext | None:
        """Where the document came from, for the prompt; ``None`` for a note without a file path."""
        metadata = document.metadata
        if document.path.startswith("observation:"):
            raw = metadata.get("path") or metadata.get("source")
            if not isinstance(raw, str) or not raw.strip():
                return None
            path = raw.strip()
            kind = detect_kind(Path(path))
            if kind is None:
                return None
            project = self._configured_project(document, None)
            return SourceContext(path=path, project=project, kind=kind).clean()
        kind = detect_kind(Path(document.path))
        if kind is None:
            return None
        root = self._root_for(document)
        path = document.path
        if root is not None and Path(path).is_relative_to(root):
            path = Path(path).relative_to(root).as_posix()
        return SourceContext(
            path=path, project=self._configured_project(document, root), kind=kind
        ).clean()

    def _root_for(self, document: Document) -> Path | None:
        target = Path(document.path)
        best: Path | None = None
        for config in self._sources:
            root = Path(os.path.abspath(config.path))
            if target.is_relative_to(root) and (best is None or len(root.parts) > len(best.parts)):
                best = root
        if best is not None:
            return best
        source = self._store.get_source(document.source_id)
        return Path(source.root_path) if source is not None else None

    def _configured_project(self, document: Document, root: Path | None) -> str | None:
        if root is not None:
            for config in self._sources:
                if Path(os.path.abspath(config.path)) == root and config.project:
                    return config.project
        value = document.metadata.get("project")
        if isinstance(value, str) and value.strip():
            return value.strip()
        if root is None:
            return None
        key = str(root)
        if key not in self._project_cache:
            self._project_cache[key] = project_for_root(root) or root.name or None
        return self._project_cache[key]

    def __call__(
        self, document: Document, chunk: Chunk, default_valid_from: datetime | None = None
    ) -> IngestReport:
        """Extract and write the claims of ``chunk``.

        A claim without a date of its own is valid from ``default_valid_from`` (else now).
        """
        result = self._extractor.extract(chunk, self._context(document))
        if result.error is not None:
            raise ExtractionFailed(result.error)
        report = IngestReport()
        for item in result.rejected:
            report.claims_rejected += 1
            report.errors.append(
                IngestError(path=document.path, message=f"claim {item.index}: {item.reason}")
            )
        for claim in result.claims:
            try:
                self._write(document, chunk, claim, result.model_id, report, default_valid_from)
            except ValueError as error:
                report.claims_rejected += 1
                report.errors.append(IngestError(path=document.path, message=str(error)))
        return report

    def _write(
        self,
        document: Document,
        chunk: Chunk,
        claim: ExtractedClaim,
        model_id: str,
        report: IngestReport,
        default_valid_from: datetime | None = None,
    ) -> None:
        predicate = self._predicates.normalize(claim.predicate)
        anchor = parse_temporal_anchor(claim.temporal_anchor)
        subject = self._resolver.resolve(claim.subject, claim.subject_type)
        object_entity = None
        if claim.object_type is not None:
            object_entity = self._resolver.resolve(claim.object, claim.object_type)
        report.entities_created += int(subject.created)
        report.entities_created += int(object_entity is not None and object_entity.created)

        now = self._clock.now()
        object_id = object_entity.entity.canonical_id if object_entity else None
        object_norm = object_id or normalize_name(claim.object)
        provenance = Provenance(
            claim_id="",
            chunk_id=chunk.chunk_id,
            doc_id=document.doc_id,
            start_offset=claim.start_offset,
            end_offset=claim.end_offset,
            quote=claim.quote,
            extractor_model=model_id,
            added_at=now,
        )
        for existing in self._store.list_claims(subject.entity.entity_id, predicate=predicate):
            if (
                existing.status is ClaimStatus.ACTIVE
                and existing.object_norm == object_norm
                and existing.object_entity_id == object_id
            ):
                self._store.add_provenance(
                    provenance.model_copy(update={"claim_id": existing.claim_id})
                )
                return
        new = Claim(
            subject_id=subject.entity.canonical_id,
            predicate=predicate,
            object_entity_id=object_id,
            object_literal=None if object_id else claim.object,
            object_norm=object_norm,
            valid_from=anchor.value or default_valid_from or now,
            valid_from_precision=anchor.precision,
            tx_from=now,
            confidence=claim.confidence,
            last_referenced_at=now,
        )
        self._store.insert_claim(new, [provenance.model_copy(update={"claim_id": new.claim_id})])
        report.claims_added += 1


class IngestPipeline:
    """Keeps the store in step with source files. Calls are serialized."""

    def __init__(
        self,
        store: Store,
        embedder: Embedder,
        *,
        settings: IngestSettings | None = None,
        clock: Clock | None = None,
        extract: ExtractStep = no_extraction,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._settings = settings or IngestSettings()
        self._clock = clock or SystemClock()
        self._extract = extract
        self._lock = threading.RLock()

    def ingest_file(
        self,
        path: str | os.PathLike[str],
        *,
        source_id: str | None = None,
        follow_symlinks: bool = True,
    ) -> IngestReport:
        """Ingest one file if its content changed.

        ``source_id`` names the source of the document. Without it, the source of the current
        version is kept, or a source whose root contains the file is used or created.
        With ``follow_symlinks=False`` a symbolic link is skipped and counted in
        ``files_skipped``.
        """
        key = _key(path)
        report = IngestReport()
        with self._lock:
            try:
                self._ingest(key, source_id, report, follow_symlinks)
            except LoadError as error:
                report.files_skipped = 1
                self._fail(report, key, "ingest", error.reason)
            except Exception as error:
                logger.debug("ingest of %r failed", key, exc_info=True)
                self._fail(report, key, "ingest", f"{type(error).__name__}: {error}")
        return report

    def ingest_files(
        self, paths: Iterable[str | os.PathLike[str]], *, source_id: str | None = None
    ) -> IngestReport:
        """Ingest each file in turn and add up the reports."""
        total = IngestReport()
        for path in paths:
            add_report(total, self.ingest_file(path, source_id=source_id))
        return total

    def delete_file(self, path: str | os.PathLike[str]) -> IngestReport:
        """Close the document of a deleted file and retract what only it supported.

        A path without a current document is left alone.
        """
        key = _key(path)
        report = IngestReport()
        with self._lock:
            try:
                with self._store.transaction():
                    closed = self._store.close_document(key)
                    if closed is None:
                        return report
                    self._store.retire_provenance(closed.doc_id)
                    retracted = self._retract_unsupported(f"deleted:{closed.doc_id}")
                    self._set_pending(key, [])
                    self._log(key, "delete", "ok", f"{retracted} claims retracted")
                report.files_deleted = 1
                report.claims_retracted = retracted
            except Exception as error:
                logger.debug("delete of %r failed", key, exc_info=True)
                self._fail(report, key, "delete", f"{type(error).__name__}: {error}")
        return report

    # --- ingestion -------------------------------------------------------------

    def _ingest(
        self,
        key: str,
        source_id: str | None,
        report: IngestReport,
        follow_symlinks: bool = True,
    ) -> None:
        loaded = load_file(
            key, max_bytes=self._settings.max_file_bytes, follow_symlinks=follow_symlinks
        )
        content_hash = text_hash(loaded.text)
        current = self._store.get_current_document(key)
        if current is not None and current.content_hash == content_hash:
            report.files_unchanged = 1
            if waiting := self._pending(key):
                self._run_extraction(current, waiting, report)
                report.claims_retracted += self._retract_unsupported(f"changed:{current.doc_id}")
            return

        chunks = self._embed_new(chunk_file(loaded, self._settings), current)
        with self._store.transaction():
            document, pending, reused = self._write_version(
                loaded, content_hash, current, source_id, chunks
            )
        report.files_ingested = 1
        report.chunks_reused = reused
        report.chunks_added = len(chunks) - reused

        self._run_extraction(document, pending, report)
        # After extraction, which may have found new support for a claim in the new chunks.
        report.claims_retracted += self._retract_unsupported(f"changed:{document.doc_id}")
        self._log(
            key,
            "ingest",
            "ok",
            f"{report.chunks_added} chunks added, {reused} reused, "
            f"{report.claims_retracted} claims retracted",
        )

    def _embed_new(self, chunks: list[Chunk], current: Document | None) -> list[Chunk]:
        """Embed the chunks that ``put_document`` will not carry over from ``current``."""
        unchanged: dict[str, list[Chunk]] = {}
        if current is not None:
            for old in self._store.get_chunks(current.doc_id):
                unchanged.setdefault(old.text_hash, []).append(old)
        new: list[int] = []
        for index, chunk in enumerate(chunks):
            matches = unchanged.get(chunk.text_hash)
            if not matches or matches.pop(0).embedding is None:
                new.append(index)
        if new:
            vectors = self._embedder.embed([chunks[index].text for index in new])
            for index, vector in zip(new, vectors, strict=True):
                chunks[index] = chunks[index].model_copy(update={"embedding": vector.tolist()})
        return chunks

    def _write_version(
        self,
        loaded: LoadedFile,
        content_hash: str,
        current: Document | None,
        source_id: str | None,
        chunks: Sequence[Chunk],
    ) -> tuple[Document, list[Chunk], int]:
        """Store the new version and move provenance to it.

        Return the document, the chunks to extract and the number of chunks carried over.
        """
        key = str(loaded.path)
        if source_id is None:
            source_id = current.source_id if current else self._source_for(loaded)
        written = self._store.put_document(
            Document(
                source_id=source_id,
                path=key,
                content_hash=content_hash,
                mtime=loaded.mtime,
                tx_from=self._clock.now(),
                metadata=loaded.metadata,
            ),
            chunks,
        )
        doc_id = written.document.doc_id
        waiting = set(self._pending(key))
        for new_id, old_id in written.carried.items():
            for record in self._store.get_chunk_provenance(old_id, live_only=True):
                self._store.add_provenance(
                    record.model_copy(update={"chunk_id": new_id, "doc_id": doc_id})
                )
        if written.previous_doc_id is not None:
            self._store.retire_provenance(written.previous_doc_id)
        pending = [
            chunk
            for chunk in written.chunks
            if (origin := written.carried.get(chunk.chunk_id)) is None or origin in waiting
        ]
        self._set_pending(key, [chunk.chunk_id for chunk in pending])
        return written.document, pending, len(written.carried)

    def _source_for(self, loaded: LoadedFile) -> str:
        for source in self._store.list_sources():
            if source.kind is loaded.kind and loaded.path.is_relative_to(source.root_path):
                return source.source_id
        source = Source(
            root_path=str(loaded.path.parent), kind=loaded.kind, added_at=self._clock.now()
        )
        self._store.add_source(source)
        return source.source_id

    # --- extraction --------------------------------------------------------------

    def _run_extraction(
        self, document: Document, chunks: Sequence[Chunk | str], report: IngestReport
    ) -> None:
        """Run the step on each chunk (or chunk id); the ones that fail stay pending."""
        if self._extract is no_extraction:
            # No model: the chunks stay pending so a later run with a model extracts them.
            return
        remaining = [item if isinstance(item, str) else item.chunk_id for item in chunks]
        for item in chunks:
            chunk = self._store.get_chunk(item) if isinstance(item, str) else item
            if chunk is not None:
                try:
                    result = self._extract(document, chunk)
                except Exception as error:
                    logger.debug("extraction of %s failed", chunk.chunk_id, exc_info=True)
                    detail = f"chunk {chunk.chunk_id}: {type(error).__name__}: {error}"
                    self._fail(report, document.path, "extract", detail)
                    continue
                if result is not None:
                    add_report(report, result)
                    for rejected in result.errors:
                        self._log(document.path, "extract", "rejected", rejected.message)
            remaining.remove(item if isinstance(item, str) else item.chunk_id)
            self._set_pending(document.path, remaining)

    def _pending(self, path: str) -> list[str]:
        return json.loads(self._store.get_meta(_PENDING_KEY + path) or "[]")

    def _set_pending(self, path: str, chunk_ids: Sequence[str]) -> None:
        value = json.dumps(list(chunk_ids))
        if value != (self._store.get_meta(_PENDING_KEY + path) or "[]"):
            self._store.set_meta(_PENDING_KEY + path, value)

    # --- claims and logging ------------------------------------------------------

    def _retract_unsupported(self, cause: str) -> int:
        claims = self._store.list_unsupported_claims()
        for claim in claims:
            self._store.revise_claim(
                claim.version_id, {"status": ClaimStatus.RETRACTED, "cause": cause}
            )
        return len(claims)

    def _log(self, path: str, event: str, status: str, detail: str) -> None:
        self._store.log_ingest(
            IngestLogEntry(
                path=path,
                event=event,
                status=status,
                detail=_clean(detail),
                at=self._clock.now(),
            )
        )

    def _fail(self, report: IngestReport, path: str, event: str, detail: str) -> None:
        detail = _clean(detail)
        report.errors.append(IngestError(path=path, message=detail))
        logger.warning("%s of %r failed: %s", event, path, detail)
        try:
            self._log(path, event, "error", detail)
        except Exception:
            logger.exception("cannot write the ingest log for %r", path)


def _key(path: str | os.PathLike[str]) -> str:
    """The path a document is stored under. Symlinks are not followed."""
    return os.path.abspath(Path(path))


def _clean(detail: str) -> str:
    """One bounded line: error text can quote untrusted file content."""
    return "".join(c if c.isprintable() else " " for c in detail[:_MAX_DETAIL_CHARS])


def add_report(total: IngestReport, part: IngestReport) -> None:
    """Add the counts and errors of ``part`` to ``total``."""
    for name in IngestReport.model_fields:
        setattr(total, name, getattr(total, name) + getattr(part, name))
