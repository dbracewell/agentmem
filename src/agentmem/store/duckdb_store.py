"""``Store`` on an embedded DuckDB database.

One process owns the file. Writes are serialized with a re-entrant lock; each thread reads
and writes through its own cursor (architecture §7).
"""

import json
import os
import stat
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Self

import duckdb
import numpy as np

from agentmem.clock import Clock, SystemClock
from agentmem.config import EmbeddingSettings, RunManifest
from agentmem.models import (
    AliasSource,
    Chunk,
    Claim,
    ClaimLink,
    ClaimStatus,
    Community,
    Document,
    Entity,
    EntityAlias,
    GardenerRun,
    GraphStats,
    IngestLogEntry,
    LinkKind,
    MergeRecord,
    Provenance,
    Source,
)
from agentmem.names import normalize_name
from agentmem.store import temporal
from agentmem.store.base import (
    ChunkHit,
    ClaimKey,
    CommunityHit,
    DocumentWrite,
    EmbeddingMismatchError,
    EntityHit,
    EntityName,
    StoreError,
    TimelineEntry,
)
from agentmem.store.migrate import Migration, has_table, migrate

MEMORY = ":memory:"

# The only statements `_provenance` can run; nothing is interpolated.
_PROVENANCE_QUERIES: Mapping[str, str] = {
    "claim_id": (
        "SELECT * FROM claim_provenance WHERE claim_id = ? AND (live OR NOT ?) "
        "ORDER BY added_at, claim_id, chunk_id, start_offset"
    ),
    "chunk_id": (
        "SELECT * FROM claim_provenance WHERE chunk_id = ? AND (live OR NOT ?) "
        "ORDER BY added_at, claim_id, chunk_id, start_offset"
    ),
}
_READ_ONLY_META = frozenset({"schema_version", "embed_model_id", "embed_dim"})
_VERSION_FIELDS = frozenset({"version_id", "claim_id", "tx_from", "tx_to"})
_CLAIM_COLUMNS = tuple(Claim.model_fields)


_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_MAX_SPILL_DEPTH = 32


def _tighten_directory(fd: int, depth: int) -> None:
    """chmod the open directory ``fd`` to 0o700 and its entries (0o700 / 0o600), by fd.

    Symlinks are never followed (O_NOFOLLOW); an error on one entry skips only that entry.
    """
    os.fchmod(fd, 0o700)
    try:
        entries = list(os.scandir(fd))
    except OSError:
        return
    for entry in entries:
        try:
            if entry.is_symlink():
                continue
            if entry.is_dir(follow_symlinks=False):
                if depth >= _MAX_SPILL_DEPTH:
                    continue
                child = os.open(entry.name, os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW, dir_fd=fd)
                try:
                    _tighten_directory(child, depth + 1)
                finally:
                    os.close(child)
            elif entry.is_file(follow_symlinks=False):
                child = os.open(entry.name, os.O_RDONLY | _O_NOFOLLOW | _O_NONBLOCK, dir_fd=fd)
                try:
                    if stat.S_ISREG(os.fstat(child).st_mode):
                        os.fchmod(child, 0o600)
                finally:
                    os.close(child)
        except OSError:
            continue  # vanished or unreadable; keep tightening the rest


class DuckDBStore:
    """Open (and create or upgrade) the database at ``path``, or ``":memory:"``.

    ``embed_model_id`` and ``embed_dim`` are recorded in a new database. For an existing one,
    a value that differs raises ``EmbeddingMismatchError``; ``None`` accepts what is stored.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        clock: Clock | None = None,
        embed_model_id: str | None = None,
        embed_dim: int | None = None,
        migrations: Sequence[Migration] | None = None,
    ) -> None:
        if embed_dim is not None and embed_dim <= 0:
            raise ValueError("embed_dim must be positive")
        database = os.fspath(path)
        # DuckDB would silently treat an empty path as an in-memory database.
        if not database.strip() or "\x00" in database:
            raise StoreError(f"invalid database path: {database!r}")
        self._clock = clock or SystemClock()
        self._write_lock = threading.RLock()
        self._cursor_lock = threading.Lock()
        self._cursors: dict[threading.Thread, duckdb.DuckDBPyConnection] = {}
        self._local = threading.local()
        self._closed = False
        self._database = database
        self._connection = _connect(database)
        try:
            self._open(embed_model_id, embed_dim, migrations)
        except duckdb.Error as error:
            self.close()
            raise StoreError(f"cannot open database {database}: {error}") from error
        except BaseException:
            self.close()
            raise

    def _open(
        self,
        model_id: str | None,
        dim: int | None,
        migrations: Sequence[Migration] | None,
    ) -> None:
        stored: dict[str, str] = {}
        if has_table(self._connection, "meta"):
            stored = dict(self._connection.execute("SELECT key, value FROM meta").fetchall())
        stored_model = stored.get("embed_model_id")
        stored_dim = stored.get("embed_dim")
        # Checked before migrating, so that a rejected database is left untouched.
        if (model_id is not None and stored_model not in (None, model_id)) or (
            dim is not None and stored_dim not in (None, str(dim))
        ):
            raise EmbeddingMismatchError(
                f"the database was built with embedding model {stored_model!r} "
                f"(dim {stored_dim}), but {model_id or stored_model!r} "
                f"(dim {dim or stored_dim}) is configured. Restore the previous [embedding] "
                "settings, or use a new database; vectors must be re-embedded to change models."
            )
        defaults = EmbeddingSettings()
        self.embed_model_id = stored_model or model_id or defaults.model
        self.embed_dim = int(stored_dim or dim or defaults.dim)
        migrate(
            self._connection,
            clock=self._clock,
            embed_dim=self.embed_dim,
            meta={"embed_model_id": self.embed_model_id, "embed_dim": str(self.embed_dim)},
            migrations=migrations,
        )
        self._tighten_wal()

    def _tighten_wal(self) -> None:
        """Backstop: DuckDB creates the WAL lazily, under the process umask."""
        if os.name != "posix" or self._database == MEMORY:
            return
        wal = Path(f"{self._database}.wal")
        try:
            if wal.is_file() and not wal.is_symlink() and (wal.stat().st_mode & 0o077):
                wal.chmod(0o600)
        except OSError:
            pass  # best effort; the file may have been checkpointed away

    def _tighten_spill(self) -> None:
        """Backstop: DuckDB creates `<db>.tmp/` spill files lazily, under the process umask."""
        if os.name != "posix" or self._database == MEMORY:
            return
        scratch = f"{self._database}.tmp"
        try:
            # O_NOFOLLOW: a symlinked scratch directory is refused, never chmod'ed through.
            fd = os.open(scratch, os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW)
        except OSError:
            return  # absent, a symlink, or unreadable
        try:
            _tighten_directory(fd, 0)
        except OSError:
            pass  # best effort; spill files come and go
        finally:
            os.close(fd)

    def close(self) -> None:
        with self._write_lock, self._cursor_lock:
            self._closed = True
            for cursor in self._cursors.values():
                cursor.close()
            self._cursors.clear()
            self._connection.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # --- connections ---------------------------------------------------------

    def transaction(self) -> AbstractContextManager[object]:
        return self._transaction()

    def _cursor(self) -> duckdb.DuckDBPyConnection:
        with self._cursor_lock:
            if self._closed:
                raise StoreError("the store is closed")
            thread = threading.current_thread()
            cursor = self._cursors.get(thread)
            if cursor is None:
                for dead in [other for other in self._cursors if not other.is_alive()]:
                    self._cursors.pop(dead).close()
                cursor = self._cursors[thread] = self._connection.cursor()
            return cursor

    @contextmanager
    def _transaction(self) -> Iterator[duckdb.DuckDBPyConnection]:
        """Run a write. Nested uses on one thread join the outer transaction."""
        with self._write_lock:
            cursor = self._cursor()
            if getattr(self._local, "in_transaction", False):
                yield cursor
                return
            cursor.begin()
            self._local.in_transaction = True
            try:
                yield cursor
                cursor.commit()
            except BaseException as error:
                cursor.rollback()
                if isinstance(error, duckdb.Error):
                    raise StoreError(f"database write failed: {error}") from error
                raise
            finally:
                self._local.in_transaction = False
                # Also after a rollback: the failed write may have spilled to `<db>.tmp/`.
                self._tighten_wal()
                self._tighten_spill()

    def _rows(self, sql: str, parameters: Sequence[Any] = ()) -> list[dict[str, Any]]:
        cursor = self._cursor()
        try:
            cursor.execute(sql, list(parameters))
            names = [column[0] for column in cursor.description]
            return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]
        except duckdb.Error as error:
            raise StoreError(f"database read failed: {error}") from error

    # --- meta ----------------------------------------------------------------

    def get_meta(self, key: str) -> str | None:
        rows = self._rows("SELECT value FROM meta WHERE key = ?", [key])
        return rows[0]["value"] if rows else None

    def set_meta(self, key: str, value: str) -> None:
        if key in _READ_ONLY_META:
            raise StoreError(f"meta key {key!r} is read-only")
        with self._transaction() as cursor:
            cursor.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?) "
                "ON CONFLICT (key) DO UPDATE SET value = excluded.value",
                [key, value],
            )

    # --- sources -------------------------------------------------------------

    def add_source(self, source: Source) -> None:
        with self._transaction() as cursor:
            cursor.execute(
                "INSERT INTO sources (source_id, root_path, kind, added_at) VALUES (?, ?, ?, ?)",
                [source.source_id, source.root_path, source.kind.value, source.added_at],
            )

    def get_source(self, source_id: str) -> Source | None:
        rows = self._rows("SELECT * FROM sources WHERE source_id = ?", [source_id])
        return Source.model_validate(rows[0]) if rows else None

    def list_sources(self) -> list[Source]:
        rows = self._rows("SELECT * FROM sources ORDER BY added_at, source_id")
        return [Source.model_validate(row) for row in rows]

    # --- documents and chunks ------------------------------------------------

    def put_document(self, document: Document, chunks: Sequence[Chunk]) -> DocumentWrite:
        if document.tx_to is not None:
            raise StoreError("a new document version must be open (tx_to=None)")
        for chunk in chunks:
            if chunk.embedding is not None and len(chunk.embedding) != self.embed_dim:
                raise StoreError(
                    f"chunk {chunk.chunk_id} has an embedding of length {len(chunk.embedding)}, "
                    f"expected {self.embed_dim}"
                )
        now = document.tx_from
        with self._transaction() as cursor:
            previous = self.get_current_document(document.path)
            unchanged: dict[str, list[Chunk]] = {}
            if previous is not None:
                for old in self.get_chunks(previous.doc_id):
                    unchanged.setdefault(old.text_hash, []).append(old)
                self._close_version(cursor, previous, now)

            stored: list[Chunk] = []
            carried: dict[str, str] = {}
            for chunk in chunks:
                update: dict[str, Any] = {"doc_id": document.doc_id, "tx_from": now, "tx_to": None}
                # Each old chunk is carried once, so repeated text maps one to one.
                if matches := unchanged.get(chunk.text_hash):
                    old = matches.pop(0)
                    carried[chunk.chunk_id] = old.chunk_id
                    if chunk.embedding is None:
                        update["embedding"] = old.embedding
                stored.append(chunk.model_copy(update=update))

            cursor.execute(
                "INSERT INTO documents (doc_id, source_id, path, content_hash, mtime, "
                "tx_from, tx_to, metadata) VALUES (?, ?, ?, ?, ?, ?, NULL, ?)",
                [
                    document.doc_id,
                    document.source_id,
                    document.path,
                    document.content_hash,
                    document.mtime,
                    now,
                    json.dumps(document.model_dump(mode="json")["metadata"]),
                ],
            )
            for chunk in stored:
                cursor.execute(
                    "INSERT INTO chunks (chunk_id, doc_id, ord, text, text_hash, start_offset, "
                    "end_offset, page, heading, embedding, tx_from, tx_to) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
                    [
                        chunk.chunk_id,
                        chunk.doc_id,
                        chunk.ord,
                        chunk.text,
                        chunk.text_hash,
                        chunk.start_offset,
                        chunk.end_offset,
                        chunk.page,
                        chunk.heading,
                        chunk.embedding,
                        chunk.tx_from,
                    ],
                )
        return DocumentWrite(
            document=document,
            chunks=stored,
            previous_doc_id=previous.doc_id if previous else None,
            carried=carried,
        )

    def close_document(self, path: str) -> Document | None:
        with self._transaction() as cursor:
            current = self.get_current_document(path)
            if current is None:
                return None
            now = self._clock.now()
            self._close_version(cursor, current, now)
        return current.model_copy(update={"tx_to": now})

    def _close_version(
        self, cursor: duckdb.DuckDBPyConnection, document: Document, at: datetime
    ) -> None:
        if at < document.tx_from:
            raise StoreError(
                f"cannot close {document.path} at {at.isoformat()}, before its current version "
                f"began ({document.tx_from.isoformat()})"
            )
        cursor.execute("UPDATE documents SET tx_to = ? WHERE doc_id = ?", [at, document.doc_id])
        cursor.execute(
            "UPDATE chunks SET tx_to = ? WHERE doc_id = ? AND tx_to IS NULL",
            [at, document.doc_id],
        )

    def get_document(self, doc_id: str) -> Document | None:
        documents = self._documents("SELECT * FROM documents WHERE doc_id = ?", [doc_id])
        return documents[0] if documents else None

    def get_current_document(self, path: str) -> Document | None:
        documents = self._documents(
            "SELECT * FROM documents WHERE path = ? AND tx_to IS NULL", [path]
        )
        return documents[0] if documents else None

    def list_current_documents(self, source_id: str | None = None) -> list[Document]:
        return self._documents(
            "SELECT * FROM documents WHERE tx_to IS NULL "
            "AND (CAST(? AS TEXT) IS NULL OR source_id = ?) ORDER BY path",
            [source_id, source_id],
        )

    def document_history(self, path: str) -> list[Document]:
        return self._documents(
            "SELECT * FROM documents WHERE path = ? ORDER BY tx_from, tx_to NULLS LAST, doc_id",
            [path],
        )

    def _documents(self, sql: str, parameters: Sequence[Any]) -> list[Document]:
        return [
            Document.model_validate({**row, "metadata": json.loads(row["metadata"])})
            for row in self._rows(sql, parameters)
        ]

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        chunks = self._chunks("SELECT * FROM chunks WHERE chunk_id = ?", [chunk_id])
        return chunks[0] if chunks else None

    def get_chunks(self, doc_id: str) -> list[Chunk]:
        return self._chunks(
            "SELECT * FROM chunks WHERE doc_id = ? ORDER BY ord, chunk_id", [doc_id]
        )

    def _chunks(self, sql: str, parameters: Sequence[Any]) -> list[Chunk]:
        chunks = []
        for row in self._rows(sql, parameters):
            if row["embedding"] is not None:
                row["embedding"] = list(row["embedding"])
            chunks.append(Chunk.model_validate(row))
        return chunks

    # --- entities and aliases ------------------------------------------------

    def add_entity(self, entity: Entity) -> Entity:
        if entity.embedding is not None and len(entity.embedding) != self.embed_dim:
            raise StoreError(
                f"entity {entity.entity_id} has an embedding of length {len(entity.embedding)}, "
                f"expected {self.embed_dim}"
            )
        with self._transaction() as cursor:
            canonical_id = entity.canonical_id
            if canonical_id != entity.entity_id:
                canonical_id = self._require_entity(canonical_id).canonical_id
            stored = entity.model_copy(
                update={
                    "norm_name": normalize_name(entity.norm_name),
                    "canonical_id": canonical_id,
                }
            )
            cursor.execute(
                "INSERT INTO entities (entity_id, name, norm_name, type, embedding, "
                "canonical_id, merged_into, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    stored.entity_id,
                    stored.name,
                    stored.norm_name,
                    stored.type,
                    stored.embedding,
                    stored.canonical_id,
                    stored.merged_into,
                    stored.created_at,
                    stored.updated_at,
                ],
            )
        return stored

    def get_entity(self, entity_id: str) -> Entity | None:
        entities = self._entities("SELECT * FROM entities WHERE entity_id = ?", [entity_id])
        return entities[0] if entities else None

    def get_canonical_entity(self, entity_id: str) -> Entity | None:
        entities = self._entities(
            "SELECT c.* FROM entities e JOIN entities c ON c.entity_id = e.canonical_id "
            "WHERE e.entity_id = ?",
            [entity_id],
        )
        return entities[0] if entities else None

    def list_entity_members(self, entity_id: str) -> list[Entity]:
        return self._entities(
            f"SELECT * FROM entities WHERE entity_id IN ({temporal.ENTITY_GROUP}) "  # noqa: S608 - constant SQL
            "ORDER BY created_at, entity_id",
            [entity_id],
        )

    def find_entities(self, name: str, *, type: str | None = None) -> list[Entity]:
        norm = normalize_name(name)
        return self._entities(
            "SELECT * FROM entities WHERE entity_id IN ("
            "SELECT canonical_id FROM entities WHERE norm_name = ? "
            "UNION SELECT e.canonical_id FROM entity_aliases a "
            "JOIN entities e ON e.entity_id = a.entity_id WHERE a.norm_alias = ?"
            ") AND (CAST(? AS TEXT) IS NULL OR type = ?) ORDER BY created_at, entity_id",
            [norm, norm, type, type],
        )

    def list_entity_names(self) -> list[EntityName]:
        rows = self._rows(
            "SELECT c.entity_id AS canonical_id, c.type, n.norm_name FROM ("
            "SELECT canonical_id, norm_name FROM entities "
            "UNION SELECT e.canonical_id, a.norm_alias FROM entity_aliases a "
            "JOIN entities e ON e.entity_id = a.entity_id"
            ") n JOIN entities c ON c.entity_id = n.canonical_id "
            "ORDER BY c.created_at, c.entity_id, n.norm_name",
            [],
        )
        return [EntityName(**row) for row in rows]

    def add_alias(self, alias: EntityAlias) -> None:
        norm = normalize_name(alias.norm_alias)
        with self._transaction() as cursor:
            self._require_entity(alias.entity_id)
            if self._rows(
                "SELECT 1 FROM entity_aliases WHERE entity_id = ? AND norm_alias = ?",
                [alias.entity_id, norm],
            ):
                return
            cursor.execute(
                "INSERT INTO entity_aliases (entity_id, alias, norm_alias, source, added_at) "
                "VALUES (?, ?, ?, ?, ?)",
                [alias.entity_id, alias.alias, norm, alias.source.value, alias.added_at],
            )

    def remove_merge_alias(self, entity_id: str, norm_alias: str) -> bool:
        norm = normalize_name(norm_alias)
        with self._transaction() as cursor:
            if not self._rows(
                "SELECT 1 FROM entity_aliases WHERE entity_id = ? AND norm_alias = ? "
                "AND source = ?",
                [entity_id, norm, AliasSource.MERGE.value],
            ):
                return False
            cursor.execute(
                "DELETE FROM entity_aliases WHERE entity_id = ? AND norm_alias = ? AND source = ?",
                [entity_id, norm, AliasSource.MERGE.value],
            )
            return True

    def list_aliases(self, entity_id: str) -> list[EntityAlias]:
        rows = self._rows(
            f"SELECT * FROM entity_aliases WHERE entity_id IN ({temporal.ENTITY_GROUP}) "  # noqa: S608 - constant SQL
            "ORDER BY added_at, norm_alias, entity_id",
            [entity_id],
        )
        return [EntityAlias.model_validate(row) for row in rows]

    def _require_entity(self, entity_id: str) -> Entity:
        entity = self.get_entity(entity_id)
        if entity is None:
            raise StoreError(f"unknown entity: {entity_id}")
        return entity

    def _entities(self, sql: str, parameters: Sequence[Any]) -> list[Entity]:
        entities = []
        for row in self._rows(sql, parameters):
            if row["embedding"] is not None:
                row["embedding"] = list(row["embedding"])
            entities.append(Entity.model_validate(row))
        return entities

    # --- claims --------------------------------------------------------------

    def insert_claim(self, claim: Claim, provenance: Sequence[Provenance] = ()) -> None:
        if claim.tx_to is not None:
            raise StoreError("a new claim version must be open (tx_to=None)")
        if any(record.claim_id != claim.claim_id for record in provenance):
            raise StoreError(f"provenance does not belong to claim {claim.claim_id}")
        with self._transaction() as cursor:
            for version in self.claim_history(claim.claim_id):
                if version.tx_to is None:
                    raise StoreError(
                        f"claim {claim.claim_id} has a current version; use revise_claim"
                    )
                if version.tx_to > claim.tx_from:
                    raise StoreError(f"claim {claim.claim_id}: versions must not overlap")
            self._insert_version(cursor, claim)
            for record in provenance:
                self.add_provenance(record)

    def _insert_version(self, cursor: duckdb.DuckDBPyConnection, claim: Claim) -> None:
        for entity_id in (claim.subject_id, claim.object_entity_id):
            if entity_id is not None:
                self._require_entity(entity_id)
        values = claim.model_dump()
        values["valid_from_precision"] = claim.valid_from_precision.value
        values["status"] = claim.status.value
        cursor.execute(
            f"INSERT INTO claims ({', '.join(_CLAIM_COLUMNS)}) "  # noqa: S608 - model field names
            f"VALUES ({', '.join('?' * len(_CLAIM_COLUMNS))})",
            [values[column] for column in _CLAIM_COLUMNS],
        )

    def close_version(self, version_id: str) -> Claim:
        with self._transaction() as cursor:
            current = self.get_claim_version(version_id)
            if current is None or current.tx_to is not None:
                raise StoreError(f"not a current claim version: {version_id}")
            now = self._clock.now()
            if now < current.tx_from:
                raise StoreError(
                    f"cannot close {version_id} at {now.isoformat()}, before it began "
                    f"({current.tx_from.isoformat()})"
                )
            cursor.execute("UPDATE claims SET tx_to = ? WHERE version_id = ?", [now, version_id])
        return current.model_copy(update={"tx_to": now})

    def revise_claim(self, version_id: str, changes: Mapping[str, Any]) -> Claim:
        if fixed := _VERSION_FIELDS & changes.keys():
            raise StoreError(f"a revision cannot set {', '.join(sorted(fixed))}")
        with self._transaction() as cursor:
            closed = self.close_version(version_id)
            values = closed.model_dump(exclude={"version_id"})
            values.update(consolidated=False)
            values.update(changes)
            values.update(tx_from=closed.tx_to, tx_to=None)
            revised = Claim.model_validate(values)
            self._insert_version(cursor, revised)
        return revised

    def get_claim(self, claim_id: str) -> Claim | None:
        claims = self._claims(
            "SELECT * FROM claims WHERE claim_id = ? AND tx_to IS NULL", [claim_id]
        )
        return claims[0] if claims else None

    def get_claim_version(self, version_id: str) -> Claim | None:
        claims = self._claims("SELECT * FROM claims WHERE version_id = ?", [version_id])
        return claims[0] if claims else None

    def claim_history(self, claim_id: str) -> list[Claim]:
        return self._claims(
            "SELECT * FROM claims WHERE claim_id = ? "
            "ORDER BY tx_from, tx_to NULLS LAST, version_id",
            [claim_id],
        )

    def list_claims(
        self, entity_id: str, *, predicate: str | None = None, include_history: bool = False
    ) -> list[Claim]:
        return self._claims(
            f"SELECT * FROM claims WHERE subject_id IN ({temporal.ENTITY_GROUP}) "  # noqa: S608 - constant SQL
            "AND (CAST(? AS TEXT) IS NULL OR predicate = ?) AND (? OR tx_to IS NULL) "
            "ORDER BY valid_from, tx_from, tx_to NULLS LAST, version_id",
            [entity_id, predicate, predicate, include_history],
        )

    def list_active_claims(
        self, *, after: str | None = None, limit: int | None = None
    ) -> list[Claim]:
        sql = (
            "SELECT * FROM claims WHERE tx_to IS NULL AND status = ? "
            "AND (CAST(? AS TEXT) IS NULL OR version_id > ?) ORDER BY version_id"
        )
        parameters = [ClaimStatus.ACTIVE.value, after, after]
        return [Claim.model_validate(row) for row in self._rows(*_limited(sql, parameters, limit))]

    def list_current_claims(self) -> list[Claim]:
        return self._claims("SELECT * FROM claims WHERE tx_to IS NULL ORDER BY version_id", [])

    def iter_current_chunks(self) -> Iterator[Chunk]:
        yield from self._chunks(
            "SELECT c.* EXCLUDE (embedding), NULL AS embedding FROM chunks c "
            "JOIN documents d ON d.doc_id = c.doc_id WHERE d.tx_to IS NULL "
            "ORDER BY d.path, c.ord, c.chunk_id",
            [],
        )

    def find_active(self, key: ClaimKey) -> list[Claim]:
        return self.query_current(key.subject_id, predicate=key.predicate)

    def list_unconsolidated_keys(self, *, limit: int | None = None) -> list[ClaimKey]:
        sql = (
            "SELECT e.canonical_id AS subject_id, c.predicate FROM claims c "
            "JOIN entities e ON e.entity_id = c.subject_id "
            "WHERE c.tx_to IS NULL AND NOT c.consolidated "
            "GROUP BY e.canonical_id, c.predicate "
            "ORDER BY min(c.tx_from), e.canonical_id, c.predicate"
        )
        return [ClaimKey(**row) for row in self._rows(*_limited(sql, [], limit))]

    def mark_consolidated(self, version_ids: Sequence[str]) -> list[Claim]:
        marked = []
        with self._transaction():
            for version_id in version_ids:
                claim = self.get_claim_version(version_id)
                if claim is None or claim.tx_to is not None or claim.consolidated:
                    continue
                marked.append(self.revise_claim(version_id, {"consolidated": True}))
        return marked

    def _claims(self, sql: str, parameters: Sequence[Any]) -> list[Claim]:
        return [Claim.model_validate(row) for row in self._rows(sql, parameters)]

    # --- bitemporal queries --------------------------------------------------

    def query_current(
        self, entity_id: str, *, predicate: str | None = None, known_at: datetime | None = None
    ) -> list[Claim]:
        return self._claims(*temporal.current(entity_id, predicate=predicate, known_at=known_at))

    def query_as_of(
        self,
        entity_id: str,
        valid_at: datetime,
        *,
        predicate: str | None = None,
        known_at: datetime | None = None,
    ) -> list[Claim]:
        return self._claims(
            *temporal.as_of(entity_id, valid_at, predicate=predicate, known_at=known_at)
        )

    def query_timeline(
        self, entity_id: str, *, predicate: str | None = None
    ) -> list[TimelineEntry]:
        claims: dict[str, Claim] = {}
        links: dict[str, list[ClaimLink]] = {}
        for row in self._rows(*temporal.timeline(entity_id, predicate=predicate)):
            target, linked_at = row.pop("link_to"), row.pop("link_tx_from")
            claim = claims.setdefault(row["version_id"], Claim.model_validate(row))
            found = links.setdefault(claim.version_id, [])
            if target is not None:
                found.append(
                    ClaimLink(
                        from_claim_id=claim.claim_id,
                        to_claim_id=target,
                        kind=LinkKind.SUPERSEDED_BY,
                        tx_from=linked_at,
                    )
                )
        by_id = {claim.claim_id: claim for claim in claims.values()}

        def holds(source: Claim, link: ClaimLink) -> bool:
            # Links cannot be retired, so drop those that no longer describe the chain: the
            # source is not superseded, or the target is gone or does not come after it.
            target = by_id.get(link.to_claim_id)
            return (
                source.status is ClaimStatus.SUPERSEDED
                and target is not None
                and target.status in (ClaimStatus.ACTIVE, ClaimStatus.SUPERSEDED)
                and target.valid_from >= source.valid_from
            )

        return [
            TimelineEntry(claim, tuple(link for link in links[version] if holds(claim, link)))
            for version, claim in claims.items()
        ]

    # --- provenance and links ------------------------------------------------

    def add_provenance(self, provenance: Provenance) -> None:
        with self._transaction() as cursor:
            self._require_claim(provenance.claim_id)
            chunk = self.get_chunk(provenance.chunk_id)
            if chunk is None or chunk.doc_id != provenance.doc_id:
                raise StoreError(f"document {provenance.doc_id} has no chunk {provenance.chunk_id}")
            if provenance.live and self._rows(
                "SELECT 1 FROM claim_provenance WHERE claim_id = ? AND chunk_id = ? AND live "
                "AND start_offset IS NOT DISTINCT FROM CAST(? AS INTEGER) "
                "AND end_offset IS NOT DISTINCT FROM CAST(? AS INTEGER)",
                [
                    provenance.claim_id,
                    provenance.chunk_id,
                    provenance.start_offset,
                    provenance.end_offset,
                ],
            ):
                return
            cursor.execute(
                "INSERT INTO claim_provenance (claim_id, chunk_id, doc_id, start_offset, "
                "end_offset, quote, extractor_model, added_at, live) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    provenance.claim_id,
                    provenance.chunk_id,
                    provenance.doc_id,
                    provenance.start_offset,
                    provenance.end_offset,
                    provenance.quote,
                    provenance.extractor_model,
                    provenance.added_at,
                    provenance.live,
                ],
            )

    def get_provenance(self, claim_id: str, *, live_only: bool = False) -> list[Provenance]:
        return self._provenance("claim_id", claim_id, live_only)

    def get_chunk_provenance(self, chunk_id: str, *, live_only: bool = False) -> list[Provenance]:
        return self._provenance("chunk_id", chunk_id, live_only)

    def _provenance(
        self, column: Literal["claim_id", "chunk_id"], value: str, live_only: bool
    ) -> list[Provenance]:
        sql = _PROVENANCE_QUERIES.get(column)
        if sql is None:
            raise ValueError(f"unsupported provenance column: {column!r}")
        rows = self._rows(sql, [value, live_only])
        return [Provenance.model_validate(row) for row in rows]

    def retire_provenance(self, doc_id: str) -> list[str]:
        with self._transaction() as cursor:
            rows = self._rows(
                "SELECT DISTINCT claim_id FROM claim_provenance WHERE doc_id = ? AND live "
                "ORDER BY claim_id",
                [doc_id],
            )
            cursor.execute(
                "UPDATE claim_provenance SET live = false WHERE doc_id = ? AND live", [doc_id]
            )
        return [row["claim_id"] for row in rows]

    def list_unsupported_claims(self) -> list[Claim]:
        return self._claims(
            "SELECT * FROM claims c WHERE c.tx_to IS NULL AND c.status <> ? AND NOT EXISTS ("
            "SELECT 1 FROM claim_provenance p WHERE p.claim_id = c.claim_id AND p.live"
            ") ORDER BY c.tx_from, c.claim_id",
            [ClaimStatus.RETRACTED.value],
        )

    def add_claim_link(self, link: ClaimLink) -> None:
        with self._transaction() as cursor:
            self._require_claim(link.from_claim_id)
            self._require_claim(link.to_claim_id)
            parameters = [link.from_claim_id, link.to_claim_id, link.kind.value]
            if self._rows(
                "SELECT 1 FROM claim_links "
                "WHERE from_claim_id = ? AND to_claim_id = ? AND kind = ?",
                parameters,
            ):
                return
            cursor.execute(
                "INSERT INTO claim_links (from_claim_id, to_claim_id, kind, tx_from) "
                "VALUES (?, ?, ?, ?)",
                [*parameters, link.tx_from],
            )

    def get_claim_links(self, claim_id: str, *, kind: LinkKind | None = None) -> list[ClaimLink]:
        value = None if kind is None else kind.value
        rows = self._rows(
            "SELECT * FROM claim_links WHERE (from_claim_id = ? OR to_claim_id = ?) "
            "AND (CAST(? AS TEXT) IS NULL OR kind = ?) "
            "ORDER BY tx_from, from_claim_id, to_claim_id",
            [claim_id, claim_id, value, value],
        )
        return [ClaimLink.model_validate(row) for row in rows]

    def _require_claim(self, claim_id: str) -> None:
        if not self._rows("SELECT 1 FROM claims WHERE claim_id = ? LIMIT 1", [claim_id]):
            raise StoreError(f"unknown claim: {claim_id}")

    # --- vector search -------------------------------------------------------

    def search_chunks(
        self, vec: Sequence[float], k: int, *, include_history: bool = False
    ) -> list[ChunkHit]:
        query = self._query_vector(vec)
        if query is None:
            return []
        sql = (
            "SELECT * FROM (SELECT *, "  # noqa: S608 - only the integer embed_dim is interpolated
            f"array_cosine_similarity(embedding, CAST(? AS FLOAT[{self.embed_dim}])) AS score "
            "FROM chunks WHERE embedding IS NOT NULL AND (? OR tx_to IS NULL)) "
            "WHERE NOT isnan(score) ORDER BY score DESC, chunk_id"
        )
        hits = []
        for row in self._rows(*_limited(sql, [query, include_history], k)):
            score = row.pop("score")
            row["embedding"] = list(row["embedding"])
            hits.append(ChunkHit(Chunk.model_validate(row), score))
        return hits

    def search_entities(self, vec: Sequence[float], k: int) -> list[EntityHit]:
        query = self._query_vector(vec)
        if query is None:
            return []
        sql = (
            "SELECT c.*, best.score FROM ("  # noqa: S608 - only the integer embed_dim is interpolated
            "SELECT canonical_id, max(score) AS score FROM (SELECT canonical_id, "
            f"array_cosine_similarity(embedding, CAST(? AS FLOAT[{self.embed_dim}])) AS score "
            "FROM entities WHERE embedding IS NOT NULL) "
            "WHERE NOT isnan(score) GROUP BY canonical_id"
            ") best JOIN entities c ON c.entity_id = best.canonical_id "
            "ORDER BY best.score DESC, c.entity_id"
        )
        hits = []
        for row in self._rows(*_limited(sql, [query], k)):
            score = row.pop("score")
            # The canonical entity may have none: a merged member can be what matched.
            if row["embedding"] is not None:
                row["embedding"] = list(row["embedding"])
            hits.append(EntityHit(Entity.model_validate(row), score))
        return hits

    def _query_vector(self, vec: Sequence[float]) -> list[float] | None:
        """``vec`` checked and scaled to unit length, or ``None`` if it is all zeros."""
        try:
            array = np.asarray(vec, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise StoreError(f"the query vector must be a sequence of numbers: {error}") from error
        if array.shape != (self.embed_dim,):
            raise StoreError(
                f"the query vector has shape {array.shape}, expected ({self.embed_dim},): "
                f"the database holds {self.embed_dim}-dimensional {self.embed_model_id!r} vectors"
            )
        if not np.isfinite(array).all():
            raise StoreError("the query vector must contain only finite values")
        largest = np.abs(array).max()
        if largest == 0:
            return None
        # Divided by the largest value first, so that the norm cannot overflow or underflow.
        array = array / largest
        return (array / np.linalg.norm(array)).tolist()

    # --- logs and runs -------------------------------------------------------

    def log_ingest(self, entry: IngestLogEntry) -> None:
        with self._transaction() as cursor:
            cursor.execute(
                'INSERT INTO ingest_log (id, path, event, status, detail, "at") '
                "VALUES (?, ?, ?, ?, ?, ?)",
                [entry.id, entry.path, entry.event, entry.status, entry.detail, entry.at],
            )

    def list_ingest_log(
        self, path: str | None = None, *, limit: int | None = None
    ) -> list[IngestLogEntry]:
        sql = (
            "SELECT * FROM ingest_log WHERE CAST(? AS TEXT) IS NULL OR path = ? "
            'ORDER BY "at" DESC, id DESC'
        )
        rows = self._rows(*_limited(sql, [path, path], limit))
        return [IngestLogEntry.model_validate(row) for row in rows]

    def save_gardener_run(self, run: GardenerRun) -> None:
        with self._transaction() as cursor:
            cursor.execute(
                "INSERT INTO gardener_runs (run_id, job, started_at, finished_at, stats, error) "
                "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (run_id) DO UPDATE SET "
                "job = excluded.job, started_at = excluded.started_at, "
                "finished_at = excluded.finished_at, stats = excluded.stats, "
                "error = excluded.error",
                [
                    run.run_id,
                    run.job,
                    run.started_at,
                    run.finished_at,
                    json.dumps(run.model_dump(mode="json")["stats"]),
                    run.error,
                ],
            )

    def list_gardener_runs(
        self, job: str | None = None, *, limit: int | None = None
    ) -> list[GardenerRun]:
        sql = (
            "SELECT * FROM gardener_runs WHERE CAST(? AS TEXT) IS NULL OR job = ? "
            "ORDER BY started_at DESC, run_id DESC"
        )
        rows = self._rows(*_limited(sql, [job, job], limit))
        return [
            GardenerRun.model_validate({**row, "stats": json.loads(row["stats"])}) for row in rows
        ]

    def graph_stats(self) -> GraphStats:
        rows = self._rows(
            "SELECT "
            "(SELECT count(*) FROM documents WHERE tx_to IS NULL) AS documents, "
            "(SELECT count(*) FROM chunks WHERE tx_to IS NULL) AS chunks, "
            "(SELECT count(*) FROM entities WHERE canonical_id = entity_id) AS entities, "
            "(SELECT count(*) FROM entities WHERE canonical_id <> entity_id) AS merged_entities, "
            "(SELECT count(DISTINCT claim_id) FROM claims WHERE tx_to IS NULL) AS claims, "
            "(SELECT count(DISTINCT claim_id) FROM claims "
            "WHERE tx_to IS NULL AND status = ?) AS active_claims, "
            "(SELECT count(*) FROM claims) AS claim_versions, "
            "(SELECT count(*) FROM communities) AS communities",
            [ClaimStatus.ACTIVE.value],
        )
        return GraphStats.model_validate(rows[0])

    def add_run(self, manifest: RunManifest) -> None:
        with self._transaction() as cursor:
            cursor.execute(
                "INSERT INTO runs (run_id, started_at, manifest) VALUES (?, ?, ?)",
                [manifest.run_id, manifest.started_at, manifest.model_dump_json()],
            )

    def get_run(self, run_id: str) -> RunManifest | None:
        rows = self._rows("SELECT manifest FROM runs WHERE run_id = ?", [run_id])
        return RunManifest.model_validate_json(rows[0]["manifest"]) if rows else None

    def insert_run_manifest(self, manifest: RunManifest) -> None:
        self.add_run(manifest)

    def list_runs(self, *, limit: int | None = None) -> list[RunManifest]:
        sql = "SELECT manifest FROM runs ORDER BY started_at DESC, run_id DESC"
        rows = self._rows(*_limited(sql, [], limit))
        return [RunManifest.model_validate_json(row["manifest"]) for row in rows]

    def start_run(self, job: str) -> GardenerRun:
        run = GardenerRun(job=job, started_at=self._clock.now())
        self.save_gardener_run(run)
        return run

    def finish_run(
        self, run_id: str, stats: Mapping[str, Any] | None = None, error: str | None = None
    ) -> GardenerRun:
        with self._transaction():
            rows = self._rows("SELECT * FROM gardener_runs WHERE run_id = ?", [run_id])
            if not rows:
                raise StoreError(f"unknown gardener run: {run_id}")
            run = _gardener_run(rows[0])
            if run.finished_at is not None:
                raise StoreError(f"gardener run {run_id} is already finished")
            finished = run.model_copy(
                update={
                    "finished_at": max(self._clock.now(), run.started_at),
                    "stats": dict(stats or {}),
                    "error": error,
                }
            )
            self.save_gardener_run(finished)
        return finished

    # --- merges --------------------------------------------------------------

    def insert_merge(self, merge: MergeRecord) -> None:
        with self._transaction() as cursor:
            cursor.execute(
                "INSERT INTO merges (merge_id, winner_id, loser_ids, reason, score, created_at, "
                "undone_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    merge.merge_id,
                    merge.winner_id,
                    json.dumps(merge.loser_ids),
                    merge.reason,
                    merge.score,
                    merge.created_at,
                    merge.undone_at,
                ],
            )

    def get_merge(self, merge_id: str) -> MergeRecord | None:
        rows = self._rows("SELECT * FROM merges WHERE merge_id = ?", [merge_id])
        return _merge(rows[0]) if rows else None

    def list_merges(
        self, *, include_undone: bool = True, limit: int | None = None
    ) -> list[MergeRecord]:
        sql = (
            "SELECT * FROM merges WHERE ? OR undone_at IS NULL "
            "ORDER BY created_at DESC, merge_id DESC"
        )
        return [_merge(row) for row in self._rows(*_limited(sql, [include_undone], limit))]

    def mark_merge_undone(self, merge_id: str) -> MergeRecord:
        with self._transaction() as cursor:
            merge = self.get_merge(merge_id)
            if merge is None:
                raise StoreError(f"unknown merge: {merge_id}")
            if merge.undone_at is not None:
                raise StoreError(f"merge {merge_id} is already undone")
            now = self._clock.now()
            cursor.execute("UPDATE merges SET undone_at = ? WHERE merge_id = ?", [now, merge_id])
        return merge.model_copy(update={"undone_at": now})

    def set_canonical(self, entity_id: str, canonical_id: str) -> list[Entity]:
        with self._transaction() as cursor:
            entity = self._require_entity(entity_id)
            target = self._require_entity(canonical_id).canonical_id
            now = self._clock.now()
            if canonical_id == entity_id:
                if entity.canonical_id == entity_id and entity.merged_into is None:
                    return []
                cursor.execute(
                    "UPDATE entities SET canonical_id = entity_id, merged_into = NULL, "
                    "updated_at = ? WHERE entity_id = ?",
                    [now, entity_id],
                )
                restored = self.get_entity(entity_id)
                return [restored] if restored is not None else []
            group = [
                row["entity_id"]
                for row in self._rows(
                    "SELECT entity_id FROM entities WHERE canonical_id = ? OR entity_id = ?",
                    [entity_id, entity_id],
                )
            ]
            if target in group:
                raise StoreError(f"cannot merge {entity_id} into {canonical_id}, one of its own")
            cursor.execute(
                "UPDATE entities SET canonical_id = ?, updated_at = ? "  # noqa: S608 - placeholders
                f"WHERE entity_id IN ({', '.join('?' * len(group))})",
                [target, now, *group],
            )
            cursor.execute(
                "UPDATE entities SET merged_into = ? WHERE entity_id = ?", [canonical_id, entity_id]
            )
            return [e for e in (self.get_entity(i) for i in group) if e is not None]

    # --- communities ---------------------------------------------------------

    def upsert_community(self, community: Community) -> None:
        if community.embedding is not None and len(community.embedding) != self.embed_dim:
            raise StoreError(
                f"community {community.community_id} has an embedding of length "
                f"{len(community.embedding)}, expected {self.embed_dim}"
            )
        with self._transaction() as cursor:
            cursor.execute(
                "INSERT INTO communities (community_id, level, member_ids, summary, "
                "summary_model, member_hash, embedding, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (community_id) DO UPDATE SET "
                "level = excluded.level, member_ids = excluded.member_ids, "
                "summary = excluded.summary, summary_model = excluded.summary_model, "
                "member_hash = excluded.member_hash, embedding = excluded.embedding, "
                "updated_at = excluded.updated_at",
                [
                    community.community_id,
                    community.level,
                    json.dumps(community.member_ids),
                    community.summary,
                    community.summary_model,
                    community.member_hash,
                    community.embedding,
                    community.updated_at,
                ],
            )

    def delete_community(self, community_id: str) -> bool:
        with self._transaction() as cursor:
            row = cursor.execute(
                "DELETE FROM communities WHERE community_id = ? RETURNING community_id",
                [community_id],
            ).fetchone()
        return row is not None

    def list_communities(self, *, level: int | None = None) -> list[Community]:
        rows = self._rows(
            "SELECT * FROM communities WHERE CAST(? AS INTEGER) IS NULL OR level = ? "
            "ORDER BY level, community_id",
            [level, level],
        )
        return [_community(row) for row in rows]

    def search_communities(
        self, vec: Sequence[float], k: int, *, level: int | None = None
    ) -> list[CommunityHit]:
        query = self._query_vector(vec)
        if query is None:
            return []
        sql = (
            "SELECT * FROM (SELECT *, "  # noqa: S608 - only the integer embed_dim is interpolated
            f"array_cosine_similarity(embedding, CAST(? AS FLOAT[{self.embed_dim}])) AS score "
            "FROM communities WHERE embedding IS NOT NULL "
            "AND (CAST(? AS INTEGER) IS NULL OR level = ?)) "
            "WHERE NOT isnan(score) ORDER BY score DESC, community_id"
        )
        hits = []
        for row in self._rows(*_limited(sql, [query, level, level], k)):
            score = row.pop("score")
            hits.append(CommunityHit(_community(row), score))
        return hits

    # --- ablation only -------------------------------------------------------

    def overwrite_claim_in_place(self, version_id: str, changes: Mapping[str, Any]) -> Claim:
        """The only ``UPDATE`` of a claim row's content. Ablation only (``--overwrite-only``)."""
        if fixed := _VERSION_FIELDS & changes.keys():
            raise StoreError(f"an overwrite cannot set {', '.join(sorted(fixed))}")
        with self._transaction() as cursor:
            current = self.get_claim_version(version_id)
            if current is None:
                raise StoreError(f"unknown claim version: {version_id}")
            values = current.model_dump()
            values.update(changes)
            updated = Claim.model_validate(values)
            for entity_id in (updated.subject_id, updated.object_entity_id):
                if entity_id is not None:
                    self._require_entity(entity_id)
            content = [c for c in _CLAIM_COLUMNS if c not in _VERSION_FIELDS]
            dumped = updated.model_dump()
            dumped["valid_from_precision"] = updated.valid_from_precision.value
            dumped["status"] = updated.status.value
            cursor.execute(
                f"UPDATE claims SET {', '.join(f'{c} = ?' for c in content)} "  # noqa: S608 - model field names
                "WHERE version_id = ?",
                [*(dumped[c] for c in content), version_id],
            )
        return updated


def _gardener_run(row: dict[str, Any]) -> GardenerRun:
    return GardenerRun.model_validate({**row, "stats": json.loads(row["stats"])})


def _merge(row: dict[str, Any]) -> MergeRecord:
    return MergeRecord.model_validate({**row, "loser_ids": json.loads(row["loser_ids"])})


def _community(row: dict[str, Any]) -> Community:
    embedding = list(row["embedding"]) if row["embedding"] is not None else None
    return Community.model_validate(
        {**row, "member_ids": json.loads(row["member_ids"]), "embedding": embedding}
    )


def _connect(database: str) -> duckdb.DuckDBPyConnection:
    try:
        if database == MEMORY:
            return duckdb.connect(database)
        path = Path(database)
        if os.name != "posix":
            path.parent.mkdir(parents=True, exist_ok=True)
            return duckdb.connect(database)
        return _connect_private(database, path)
    except (OSError, duckdb.Error) as error:
        message = str(error).lower()
        # DuckDB's wording on POSIX and on Windows.
        if "could not set lock" in message or "used by another process" in message:
            raise StoreError(
                f"database is in use by `agentmem serve` or another process: {database}"
            ) from error
        raise StoreError(f"cannot open database {database}: {error}") from error


_UMASK_LOCK = threading.Lock()


def _connect_private(database: str, path: Path) -> duckdb.DuckDBPyConnection:
    """Open `database` so what this call creates starts owner-only (POSIX).

    The umask is process-wide, so it is tightened and restored under a lock.
    Existing directories and files keep their modes.
    """
    created: list[Path] = []
    directory = path.parent
    while not directory.exists() and directory != directory.parent:
        created.append(directory)
        directory = directory.parent
    sidecars = [Path(f"{database}.wal"), Path(f"{database}.tmp")]
    pre_existing = {sidecar for sidecar in sidecars if sidecar.exists()}
    new_file = not path.exists()
    with _UMASK_LOCK:
        previous = os.umask(0o077)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            connection = duckdb.connect(database)
        finally:
            os.umask(previous)
    for created_directory in created:
        if created_directory.is_dir() and not created_directory.is_symlink():
            created_directory.chmod(0o700)
    if new_file:
        path.chmod(0o600)
    for sidecar in sidecars:  # backstop; the WAL may appear after the umask is restored
        if sidecar not in pre_existing and sidecar.exists() and not sidecar.is_symlink():
            sidecar.chmod(0o700 if sidecar.is_dir() else 0o600)
    return connection


def _limited(sql: str, parameters: list[Any], limit: int | None) -> tuple[str, list[Any]]:
    if limit is None:
        return sql, parameters
    if limit < 0:
        raise ValueError("limit must not be negative")
    return f"{sql} LIMIT ?", [*parameters, limit]
