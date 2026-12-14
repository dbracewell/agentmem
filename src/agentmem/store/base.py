"""The persistence interface (architecture §4.4). Implementations live next to it.

Later stories add methods to ``Store``; existing signatures do not change.
"""

from collections.abc import Sequence
from typing import Protocol

from agentmem.config import RunManifest
from agentmem.models import Chunk, Document, GardenerRun, IngestLogEntry, Model, Source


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


class Store(Protocol):
    """The only persistence API. Writes are safe to call from several threads."""

    def close(self) -> None: ...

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
