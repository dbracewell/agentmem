"""``MemoryEngine``, the single facade over the store and the pipelines (architecture §4.1)."""

import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Self

import numpy as np

from agentmem.clock import Clock, SystemClock
from agentmem.config import DEFAULT_CONFIG_FILE, Settings
from agentmem.embed.base import Embedder
from agentmem.embed.factory import create_embedder, embedding_identity
from agentmem.extract.extractor import ClaimExtractor
from agentmem.extract.predicates import PredicateRegistry
from agentmem.extract.resolver import EntityResolver
from agentmem.ingest.loaders import detect_kind
from agentmem.ingest.pipeline import (
    ClaimExtractionStep,
    ExtractStep,
    IngestPipeline,
    add_report,
    no_extraction,
)
from agentmem.llm.routing import ModelRouter, TaskClass
from agentmem.models import GraphStats, IngestError, IngestReport
from agentmem.store.duckdb_store import DuckDBStore

logger = logging.getLogger(__name__)

# Never scanned in a directory, besides hidden files and folders.
_SKIPPED_DIRS = frozenset({"node_modules", "__pycache__"})


class MemoryEngine:
    """Open with ``MemoryEngine.open`` and ``close`` when done (or use as a context manager)."""

    def __init__(
        self,
        settings: Settings,
        store: DuckDBStore,
        embedder: Embedder,
        *,
        clock: Clock,
        router: ModelRouter | None = None,
    ) -> None:
        self.settings = settings
        self._store = store
        self._embedder = embedder
        self._router = router
        step: ExtractStep = no_extraction
        if router is None:
            logger.info("no model router: claims are not extracted")
        else:
            step = ClaimExtractionStep(
                store,
                ClaimExtractor(
                    router.client(TaskClass.EXTRACTION),
                    max_retries=settings.extraction.max_retries,
                ),
                EntityResolver(store, embedder, settings.resolver, clock=clock),
                PredicateRegistry.load(),
                clock=clock,
            )
        self._pipeline = IngestPipeline(
            store, embedder, settings=settings.ingest, clock=clock, extract=step
        )

    @classmethod
    def open(
        cls,
        settings: Settings,
        *,
        clock: Clock | None = None,
        embedder: Embedder | None = None,
        router: ModelRouter | None = None,
    ) -> Self:
        """Open (and create or upgrade) the database at ``settings.db_path``.

        Without an ``embedder``, the configured one is loaded at the first use, so that opening
        a database never needs a model. Raise ``StoreError`` if the database cannot be opened.
        """
        clock = clock or SystemClock()
        embedder = embedder or _LazyEmbedder(settings)
        store = DuckDBStore(
            settings.db_path,
            clock=clock,
            embed_model_id=embedder.model_id,
            embed_dim=embedder.dim,
        )
        return cls(settings, store, embedder, clock=clock, router=router)

    def ingest_path(
        self,
        path: str | os.PathLike[str],
        *,
        skip: Sequence[str | os.PathLike[str]] = (),
    ) -> IngestReport:
        """Ingest a file, or every supported file under a directory, if it changed.

        A directory scan skips hidden entries, symbolic links, dependency caches,
        ``agentmem.toml`` and the files in ``skip`` such as a custom config file (it may hold
        API keys). Failures of single files are in the report's ``errors``. Raise
        ``FileNotFoundError`` if ``path`` does not exist, ``ValueError`` if a ``~user`` in it
        is unknown, and ``EmbedderError`` if the embedding model cannot be loaded.
        """
        target = _absolute(path)
        skipped = set()
        for item in skip:
            try:
                skipped.add(os.path.realpath(_absolute(item)))
            except ValueError:
                continue
        if not os.path.exists(target):
            raise FileNotFoundError(f"no such file or directory: {target}")
        if isinstance(self._embedder, _LazyEmbedder):
            self._embedder.load()  # fail once here, not once per file
        if not os.path.isdir(target):
            return self._pipeline.ingest_file(target)

        report = IngestReport()

        def unreadable(error: OSError) -> None:
            report.errors.append(
                IngestError(path=str(error.filename), message=f"cannot read: {error.strerror}")
            )

        cache = self.settings.embedding.cache_dir.resolve()

        for folder, directories, names in os.walk(target, onerror=unreadable):
            directories[:] = sorted(
                name
                for name in directories
                if not name.startswith(".")
                and name not in _SKIPPED_DIRS
                and Path(folder, name).resolve() != cache
            )
            for name in sorted(names):
                file = Path(folder, name)
                if name.startswith(".") or name == DEFAULT_CONFIG_FILE or detect_kind(file) is None:
                    continue
                if skipped and os.path.realpath(file) in skipped:
                    continue
                if file.is_symlink():
                    # It could point anywhere, for example at a private key.
                    logger.info("skipping symbolic link %r", str(file))
                    report.files_skipped += 1
                    continue
                add_report(report, self._pipeline.ingest_file(file))
        return report

    def delete_path(self, path: str | os.PathLike[str]) -> IngestReport:
        """Forget a deleted file, or every ingested file under a deleted directory."""
        target = _absolute(path)
        prefix = os.path.join(target, "")
        report = IngestReport()
        for document in self._store.list_current_documents():
            if document.path == target or document.path.startswith(prefix):
                add_report(report, self._pipeline.delete_file(document.path))
        return report

    def document_paths(self) -> list[str]:
        """The paths of the files that are currently ingested."""
        return [document.path for document in self._store.list_current_documents()]

    def stats(self) -> GraphStats:
        return self._store.graph_stats()

    def close(self) -> None:
        self._store.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class _LazyEmbedder:
    """The configured embedder, created when first needed."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._loaded: Embedder | None = None
        self.model_id, self.dim = embedding_identity(settings)

    def load(self) -> Embedder:
        if self._loaded is None:
            self._loaded = create_embedder(self._settings)
        return self._loaded

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        return self.load().embed(texts)


def _absolute(path: str | os.PathLike[str]) -> str:
    """Make ``path`` absolute. Raise ``ValueError`` if a ``~user`` cannot be expanded."""
    try:
        return os.path.abspath(Path(path).expanduser())
    except RuntimeError as error:
        raise ValueError(f"cannot expand the home directory in {str(path)!r}") from error
