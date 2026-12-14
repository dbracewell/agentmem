"""``Store`` on an embedded DuckDB database.

One process owns the file. Writes are serialized with a re-entrant lock; each thread reads
and writes through its own cursor (architecture §7).
"""

import json
import os
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Self

import duckdb

from agentmem.clock import Clock, SystemClock
from agentmem.config import EmbeddingSettings, RunManifest
from agentmem.models import Chunk, Document, GardenerRun, IngestLogEntry, Source
from agentmem.store.base import DocumentWrite, EmbeddingMismatchError, StoreError
from agentmem.store.migrate import Migration, has_table, migrate

MEMORY = ":memory:"
_READ_ONLY_META = frozenset({"schema_version", "embed_model_id", "embed_dim"})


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

    def add_run(self, manifest: RunManifest) -> None:
        with self._transaction() as cursor:
            cursor.execute(
                "INSERT INTO runs (run_id, started_at, manifest) VALUES (?, ?, ?)",
                [manifest.run_id, manifest.started_at, manifest.model_dump_json()],
            )

    def get_run(self, run_id: str) -> RunManifest | None:
        rows = self._rows("SELECT manifest FROM runs WHERE run_id = ?", [run_id])
        return RunManifest.model_validate_json(rows[0]["manifest"]) if rows else None


def _connect(database: str) -> duckdb.DuckDBPyConnection:
    try:
        if database != MEMORY:
            Path(database).parent.mkdir(parents=True, exist_ok=True)
        return duckdb.connect(database)
    except (OSError, duckdb.Error) as error:
        if "lock" in str(error).lower():
            raise StoreError(
                f"database {database} is in use by another process (is `agentmem serve` running?)"
            ) from error
        raise StoreError(f"cannot open database {database}: {error}") from error


def _limited(sql: str, parameters: list[Any], limit: int | None) -> tuple[str, list[Any]]:
    if limit is None:
        return sql, parameters
    if limit < 0:
        raise ValueError("limit must not be negative")
    return f"{sql} LIMIT ?", [*parameters, limit]
