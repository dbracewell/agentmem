"""``SourceWatcher``: keep the configured sources ingested as files change (architecture §2, §7).

A watchdog observer thread only records paths in a debounce table. One worker thread takes the
paths that have been quiet for ``debounce_seconds`` and ingests (or forgets) each, so rapid
events for one path cause one ingest and a failing file never stops the worker.
"""

import logging
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer
from watchdog.observers.api import BaseObserver

from agentmem.config import DEFAULT_CONFIG_FILE, SourceConfig
from agentmem.engine import MemoryEngine
from agentmem.ingest.loaders import detect_kind
from agentmem.ingest.pipeline import add_report
from agentmem.models import IngestReport

logger = logging.getLogger(__name__)

_SKIPPED_DIRS = frozenset({"node_modules", "__pycache__"})
_JOIN_SECONDS = 5.0


class SourceWatcher:
    """Reconcile the sources with the database, then follow changes until ``stop()``."""

    def __init__(
        self,
        engine: MemoryEngine,
        sources: list[SourceConfig],
        *,
        debounce_seconds: float = 1.0,
        monotonic: Callable[[], float] = time.monotonic,
        join_seconds: float = _JOIN_SECONDS,
    ) -> None:
        self._join_seconds = join_seconds
        self._engine = engine
        self._sources = [(os.path.abspath(source.path), source) for source in sources]
        self._debounce = debounce_seconds
        self._monotonic = monotonic
        self._due: dict[str, float] = {}
        self._wake = threading.Condition()
        self._stopping = False
        self._observer: BaseObserver | None = None
        self._worker: threading.Thread | None = None

    # --- startup scan ---------------------------------------------------------

    def reconcile(self) -> IngestReport:
        """Ingest new and changed files under the sources and forget files that are gone."""
        report = IngestReport()
        for root, source in self._sources:
            if not os.path.isdir(root):
                if os.path.isfile(root):
                    if self._wanted_file(root, source):
                        self._ingest(root, report)
                else:
                    logger.warning("source %r does not exist", root)
                continue
            for file in self._files(root, source):
                self._ingest(file, report)
        for path in self._engine.document_paths():
            if self._accepts(path) and not os.path.lexists(path):
                add_report(report, self._engine.delete_path(path))
        return report

    def _files(self, root: str, source: SourceConfig) -> list[str]:
        found: list[str] = []
        for folder, directories, names in os.walk(root):
            directories[:] = sorted(
                name
                for name in directories
                if not name.startswith(".") and name not in _SKIPPED_DIRS
            )
            for name in sorted(names):
                path = os.path.join(folder, name)
                if self._wanted_file(path, source):
                    found.append(path)
        return found

    def _ingest(self, path: str, report: IngestReport) -> None:
        try:
            add_report(report, self._engine.ingest_path(path, follow_symlinks=False))
        except Exception:
            logger.exception("ingest of %r failed", path)

    # --- events ---------------------------------------------------------------

    def notify(self, path: str | os.PathLike[str]) -> bool:
        """Record that ``path`` changed; it is handled once it has been quiet for the debounce."""
        absolute = os.path.abspath(path)
        if not self._accepts(absolute):
            return False
        with self._wake:
            self._due[absolute] = self._monotonic() + self._debounce
            self._wake.notify()
        return True

    def process_due(self) -> int:
        """Handle every path whose debounce interval is over; return how many."""
        now = self._monotonic()
        with self._wake:
            ready = sorted(path for path, due in self._due.items() if due <= now)
            for path in ready:
                del self._due[path]
        for path in ready:
            if self._stopping:
                break
            self._handle(path)
        return len(ready)

    def _handle(self, path: str) -> None:
        # The state may have changed during the debounce: check everything again.
        try:
            source = self._match(path)
            if source is None:
                return
            if os.path.isdir(path):
                for file in self._files(path, source):
                    if self._stopping:
                        logger.info("stop requested: skipping the rest of %r", path)
                        break
                    self._ingest(file, IngestReport())
            elif os.path.lexists(path):
                if self._wanted_file(path, source):
                    self._engine.ingest_path(path, follow_symlinks=False)
            else:
                self._engine.delete_path(path)
        except Exception:
            logger.exception("handling a change to %r failed", path)

    def _accepts(self, path: str) -> bool:
        return self._match(path) is not None

    def _match(self, path: str) -> SourceConfig | None:
        """The source that takes ``path``: inside it, with no hidden, skipped or linked part.

        An existing file must also be of a wanted kind. A path that is gone matches by location
        alone, so that its document can be forgotten.
        """
        for root, source in self._sources:
            prefix = os.path.join(root, "")
            if path != root and not path.startswith(prefix):
                continue
            parts = Path(path[len(prefix) :]).parts if path != root else ()
            if any(p.startswith(".") or p in _SKIPPED_DIRS for p in parts):
                continue
            if parts and parts[-1] == DEFAULT_CONFIG_FILE:
                continue
            if path == root:
                # A configured directory may itself be a link; a configured file may not.
                if os.path.isfile(path) and not self._wanted_file(path, source):
                    continue
            else:
                current = root
                if any(os.path.islink(current := os.path.join(current, p)) for p in parts):
                    continue
                if os.path.isfile(path) and not self._wanted_file(path, source):
                    continue
            return source
        return None

    @staticmethod
    def _wanted_file(path: str, source: SourceConfig) -> bool:
        name = os.path.basename(path)
        if name.startswith(".") or name == DEFAULT_CONFIG_FILE or os.path.islink(path):
            return False
        kind = detect_kind(Path(path))
        return kind is not None and (source.kind is None or kind == source.kind)

    # --- threads --------------------------------------------------------------

    def start(self) -> None:
        """Start the observer and the worker thread."""
        if self._worker is not None:
            raise RuntimeError("the watcher is already started")
        self._stopping = False
        handler = _Handler(self)
        observer = Observer()
        for root, _ in self._sources:
            if os.path.isdir(root):
                observer.schedule(handler, root, recursive=True)
        self._worker = threading.Thread(target=self._run, name="agentmem-ingest", daemon=True)
        self._worker.start()
        observer.start()
        self._observer = observer

    def _run(self) -> None:
        while True:
            with self._wake:
                if self._stopping:
                    return
                now = self._monotonic()
                next_due = min(self._due.values(), default=None)
                if next_due is None:
                    self._wake.wait()
                elif next_due > now:
                    self._wake.wait(next_due - now)
                if self._stopping:
                    return
            self.process_due()

    def stop(self) -> None:
        """Stop both threads and wait briefly for them."""
        with self._wake:
            self._stopping = True
            self._wake.notify_all()
        if self._observer is not None:
            self._observer.stop()
            if self._observer.is_alive():
                self._observer.join(self._join_seconds)
            self._observer = None
        if self._worker is not None:
            self._worker.join(self._join_seconds)
            if self._worker.is_alive():
                logger.warning(
                    "the ingest worker is still running after %.1fs; it stops after its "
                    "current file",
                    self._join_seconds,
                )
            self._worker = None

    def wait(self) -> None:
        """Block until ``stop()`` is called (or the caller is interrupted)."""
        with self._wake:
            while not self._stopping:
                self._wake.wait(0.5)


class _Handler(FileSystemEventHandler):
    def __init__(self, watcher: SourceWatcher) -> None:
        self._watcher = watcher

    def on_any_event(self, event: FileSystemEvent) -> None:
        if event.event_type in ("opened", "closed", "closed_no_write"):
            return
        for raw in (event.src_path, getattr(event, "dest_path", "")):
            if raw:
                self._watcher.notify(os.fsdecode(raw))
