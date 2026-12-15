"""Extra checks for S-012 (SourceWatcher), written independently of the engineer's tests."""

import shutil
import threading
import time

import pytest

from agentmem.config import SourceConfig
from agentmem.ingest.watcher import SourceWatcher


def make_watcher(engine, root, *, debounce=1.0, ticker=None):
    monotonic = ticker if ticker is not None else (lambda: 100.0)
    return SourceWatcher(
        engine,
        [SourceConfig(path=str(root))],
        debounce_seconds=debounce,
        monotonic=monotonic,
    )


def test_rapid_events_coalesce_in_the_worker_thread(engine, tmp_path, monkeypatch):
    """AC: several rapid events for one path produce one ingest after the debounce.

    The source is a single file, so no directory is scheduled and only the worker thread runs:
    any second ingest here would have to come from the debounce queue itself.
    """
    note = tmp_path / "a.md"
    note.write_text("one")
    watcher = SourceWatcher(engine, [SourceConfig(path=str(note))], debounce_seconds=0.5)
    calls: list[str] = []
    real = engine.ingest_path
    monkeypatch.setattr(
        engine, "ingest_path", lambda p, **kw: calls.append(str(p)) or real(p, **kw)
    )

    watcher.start()
    try:
        for _ in range(6):
            watcher.notify(note)
            time.sleep(0.01)  # all six well inside one debounce interval
        deadline = time.monotonic() + 5
        while not calls and time.monotonic() < deadline:
            time.sleep(0.05)
        assert calls, "the worker never handled the queued path"
        time.sleep(1.0)  # comfortably past the debounce: no second ingest follows
        assert calls == [str(note)]
        assert engine.document_paths() == [str(note)]
    finally:
        watcher.stop()


def test_debounce_is_per_path(engine, tmp_path):
    """Coalescing one path must not hold back another path."""

    class Ticker:
        now = 0.0

        def __call__(self) -> float:
            return self.now

    ticker = Ticker()
    watcher = make_watcher(engine, tmp_path, debounce=1.0, ticker=ticker)
    first, second = tmp_path / "a.md", tmp_path / "b.md"
    first.write_text("a")
    second.write_text("b")

    watcher.notify(first)
    ticker.now = 1.5  # the first path has passed its debounce, the second has not
    watcher.notify(second)
    assert watcher.process_due() == 1
    assert engine.document_paths() == [str(first)]

    ticker.now = 3.0
    assert watcher.process_due() == 1
    assert set(engine.document_paths()) == {str(first), str(second)}


def test_stop_with_events_queued_joins_both_threads(engine, tmp_path):
    """AC: stop() joins the observer and the worker threads promptly."""
    (tmp_path / "a.md").write_text("one")
    # A long debounce: the queued path stays inside it.
    watcher = make_watcher(engine, tmp_path, debounce=60.0)
    watcher.start()
    observer = watcher._observer
    worker = watcher._worker
    assert observer is not None and worker is not None
    assert watcher.notify(tmp_path / "a.md")
    time.sleep(0.2)  # give the worker time to park in its condition wait

    started = time.monotonic()
    watcher.stop()
    elapsed = time.monotonic() - started

    assert elapsed < 3, f"stop() took {elapsed:.2f}s"
    assert not observer.is_alive()
    assert not worker.is_alive()
    live = {thread.name for thread in threading.enumerate()}
    assert worker.name not in live
    assert observer.name not in live
    assert watcher._due, "the queued path should not have been handled"


def test_restart_after_stop_works(engine, tmp_path):
    watcher = make_watcher(engine, tmp_path)
    watcher.start()
    watcher.stop()
    watcher.start()
    try:
        assert watcher._observer is not None and watcher._observer.is_alive()
    finally:
        watcher.stop()


def test_reconcile_of_a_missing_source_is_only_a_warning(engine, tmp_path, caplog):
    watcher = make_watcher(engine, tmp_path / "gone")
    with caplog.at_level("WARNING"):
        report = watcher.reconcile()
    assert (report.files_ingested, report.files_deleted) == (0, 0)
    assert "does not exist" in caplog.text
    watcher.start()  # scheduling a source that is not there must not fail
    watcher.stop()


def test_reconcile_ingests_a_single_file_source(engine, tmp_path):
    note = tmp_path / "a.md"
    note.write_text("Alice likes tea.")
    watcher = make_watcher(engine, note)
    assert watcher.reconcile().files_ingested == 1
    assert engine.document_paths() == [str(note)]

    note.write_text("Alice likes coffee.")
    assert watcher.reconcile().files_ingested == 1

    note.unlink()
    assert watcher.reconcile().files_deleted == 1
    assert engine.document_paths() == []


def test_start_with_no_existing_source_still_runs_a_worker(engine, tmp_path):
    """The worker must not be left behind by stop() when no source could be scheduled."""
    watcher = make_watcher(engine, tmp_path / "gone")
    watcher.start()
    try:
        assert any(thread.name == "agentmem-ingest" for thread in threading.enumerate())
    finally:
        watcher.stop()
    assert not any(thread.name == "agentmem-ingest" for thread in threading.enumerate())


@pytest.mark.parametrize(("kind", "wanted"), [("markdown", "a.md"), ("code", "b.py")])
def test_kind_filter_is_applied_when_reconciling(engine, tmp_path, kind, wanted):
    root = tmp_path / "src"
    root.mkdir()
    (root / "a.md").write_text("markdown body")
    (root / "b.py").write_text("x = 1\n")
    (root / "notes.txt").write_text("plain text")
    watcher = SourceWatcher(engine, [SourceConfig(path=str(root), kind=kind)])
    watcher.reconcile()
    assert engine.document_paths() == [str(root / wanted)]


def test_reconcile_deletes_documents_of_a_removed_directory(engine, tmp_path):
    """AC: files gone since the last run are forgotten, including a whole folder of them."""
    root = tmp_path / "src"
    (root / "keep").mkdir(parents=True)
    (root / "keep" / "a.md").write_text("kept")
    (root / "gone").mkdir()
    (root / "gone" / "b.md").write_text("first")
    (root / "gone" / "c.md").write_text("second")
    watcher = make_watcher(engine, root)
    watcher.reconcile()
    assert len(engine.document_paths()) == 3

    shutil.rmtree(root / "gone")
    report = watcher.reconcile()
    assert report.files_deleted == 2
    assert engine.document_paths() == [str(root / "keep" / "a.md")]
