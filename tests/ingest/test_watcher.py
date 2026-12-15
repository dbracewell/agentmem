import threading
import time

from agentmem.config import SourceConfig
from agentmem.ingest.watcher import SourceWatcher


class Ticker:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def make(engine, root, *, kind=None, ticker=None):
    ticker = ticker or Ticker()
    watcher = SourceWatcher(
        engine, [SourceConfig(path=str(root), kind=kind)], debounce_seconds=1.0, monotonic=ticker
    )
    return watcher, ticker


def paths(engine):
    return set(engine.document_paths())


def test_reconcile_ingests_new_skips_unchanged_and_ingests_changed(engine, tmp_path):
    note = tmp_path / "a.md"
    note.write_text("# A\n\nAlice likes tea.\n")
    watcher, _ = make(engine, tmp_path)

    assert watcher.reconcile().files_ingested == 1
    again = watcher.reconcile()
    assert (again.files_ingested, again.files_unchanged) == (0, 1)

    note.write_text("# A\n\nAlice likes coffee.\n")
    assert watcher.reconcile().files_ingested == 1


def test_reconcile_deletes_removed_files(engine, tmp_path):
    (tmp_path / "a.md").write_text("alpha text")
    (tmp_path / "b.md").write_text("beta text")
    watcher, _ = make(engine, tmp_path)
    watcher.reconcile()
    assert len(paths(engine)) == 2

    (tmp_path / "a.md").unlink()
    report = watcher.reconcile()
    assert report.files_deleted == 1
    assert paths(engine) == {str(tmp_path / "b.md")}


def test_reconcile_skips_symlinks_hidden_config_and_other_kinds(engine, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.md").write_text("secret")
    root = tmp_path / "src"
    root.mkdir()
    (root / "ok.md").write_text("fine")
    (root / "agentmem.toml").write_text("api_key = 'x'")
    (root / ".hidden.md").write_text("hidden")
    (root / "code.py").write_text("x = 1\n")
    (root / "link.md").symlink_to(outside / "secret.md")
    watcher, _ = make(engine, root, kind=None)
    watcher.reconcile()
    assert paths(engine) == {str(root / "ok.md"), str(root / "code.py")}

    markdown_only, _ = make(engine, root, kind="markdown")
    assert not markdown_only.notify(root / "code.py")
    assert markdown_only.notify(root / "ok.md")


def test_rapid_events_for_one_path_ingest_once(engine, tmp_path, monkeypatch):
    note = tmp_path / "a.md"
    note.write_text("one")
    watcher, ticker = make(engine, tmp_path)
    calls: list[str] = []
    real = engine.ingest_path
    monkeypatch.setattr(
        engine, "ingest_path", lambda p, **kw: calls.append(str(p)) or real(p, **kw)
    )

    for _ in range(5):
        watcher.notify(note)
        ticker.now += 0.4
    assert watcher.process_due() == 0  # still inside the debounce of the last event
    ticker.now += 1.0
    assert watcher.process_due() == 1
    assert calls == [str(note)]
    assert watcher.process_due() == 0


def test_deleted_file_is_forgotten(engine, tmp_path):
    note = tmp_path / "a.md"
    note.write_text("one")
    watcher, ticker = make(engine, tmp_path)
    watcher.reconcile()
    note.unlink()
    watcher.notify(note)
    ticker.now += 2
    watcher.process_due()
    assert paths(engine) == set()


def test_failing_ingest_is_logged_and_does_not_stop_processing(
    engine, tmp_path, monkeypatch, caplog
):
    bad, good = tmp_path / "a.md", tmp_path / "b.md"
    bad.write_text("bad")
    good.write_text("good")
    watcher, ticker = make(engine, tmp_path)
    real = engine.ingest_path

    def flaky(path, **kwargs):
        if str(path) == str(bad):
            raise RuntimeError("boom")
        return real(path, **kwargs)

    monkeypatch.setattr(engine, "ingest_path", flaky)
    watcher.notify(bad)
    watcher.notify(good)
    ticker.now += 2
    with caplog.at_level("ERROR"):
        assert watcher.process_due() == 2
    assert "boom" in caplog.text
    assert paths(engine) == {str(good)}


def test_worker_thread_survives_a_failing_ingest(engine, tmp_path, monkeypatch, caplog):
    """AC: a failing ingest of one file is logged and does not stop the worker."""
    bad = tmp_path / "a.md"
    bad.write_text("bad")
    watcher = SourceWatcher(engine, [SourceConfig(path=str(tmp_path))], debounce_seconds=0.0)
    real = engine.ingest_path

    def boom(path, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(engine, "ingest_path", boom)
    watcher.start()
    try:
        with caplog.at_level("ERROR"):
            watcher.notify(bad)
            deadline = time.monotonic() + 5
            while "boom" not in caplog.text and time.monotonic() < deadline:
                time.sleep(0.05)
        assert "boom" in caplog.text  # logged, and the worker loop kept running

        monkeypatch.setattr(engine, "ingest_path", real)  # the failure was transient
        good = tmp_path / "b.md"
        good.write_text("good")
        watcher.notify(good)
        deadline = time.monotonic() + 5
        while str(good) not in paths(engine) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert str(good) in paths(engine)
    finally:
        watcher.stop()


def test_start_and_stop_join_threads_promptly(engine, tmp_path):
    watcher, _ = make(engine, tmp_path)
    watcher.start()
    started = time.monotonic()
    watcher.stop()
    assert time.monotonic() - started < 3
    assert not any(t.name == "agentmem-ingest" for t in threading.enumerate())


def test_stop_joins_the_observer_thread(engine, tmp_path):
    """AC: stop() joins the observer and worker threads promptly."""
    watcher, _ = make(engine, tmp_path)
    watcher.start()
    observer = watcher._observer
    assert observer is not None and observer.is_alive()

    started = time.monotonic()
    watcher.stop()
    elapsed = time.monotonic() - started

    assert elapsed < 3
    assert not observer.is_alive()
    assert observer.name not in {thread.name for thread in threading.enumerate()}


def test_os_event_smoke(engine, tmp_path):
    watcher = SourceWatcher(engine, [SourceConfig(path=str(tmp_path))], debounce_seconds=0.05)
    watcher.start()
    try:
        (tmp_path / "new.md").write_text("hello world")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not paths(engine):
            time.sleep(0.05)
    finally:
        watcher.stop()
    assert paths(engine) == {str((tmp_path / "new.md").resolve())} or paths(engine) == {
        str(tmp_path / "new.md")
    }


def test_kind_filter_is_checked_again_when_handling(engine, tmp_path):
    secret = tmp_path / "secrets.yaml"
    watcher, ticker = make(engine, tmp_path, kind="markdown")
    assert watcher.notify(secret)  # gone: accepted by location, so a document could be forgotten
    secret.write_text("key: value")  # recreated within the debounce
    ticker.now += 2
    watcher.process_due()
    assert paths(engine) == set()


def test_paths_below_a_linked_directory_are_not_ingested(engine, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.md").write_text("secret")
    root = tmp_path / "src"
    root.mkdir()
    (root / "dir").symlink_to(outside, target_is_directory=True)
    watcher, ticker = make(engine, root)

    assert not watcher.notify(root / "dir" / "secret.md")
    watcher.reconcile()
    assert paths(engine) == set()

    real = root / "real"
    real.mkdir()
    (real / "a.md").write_text("fine")
    assert watcher.notify(real / "a.md")
    real_a = real / "a.md"
    real_a.unlink()
    real.rmdir()
    real.symlink_to(outside, target_is_directory=True)  # swapped during the debounce
    ticker.now += 2
    watcher.process_due()
    assert paths(engine) == set()


def test_single_file_source_must_be_wanted(engine, tmp_path):
    target = tmp_path / "real.yaml"
    target.write_text("a: 1")
    link = tmp_path / "link.md"
    link.symlink_to(target)
    for path in (target, link):
        watcher, _ = make(engine, path, kind="markdown")
        watcher.reconcile()
    assert paths(engine) == set()


def test_directory_event_with_one_failing_file_ingests_the_rest(
    engine, tmp_path, monkeypatch, caplog
):
    sub = tmp_path / "sub"
    sub.mkdir()
    for name in ("a.md", "b.md", "c.md"):
        (sub / name).write_text("text " + name)
    watcher, ticker = make(engine, tmp_path)
    real = engine.ingest_path

    def flaky(path, **kwargs):
        if str(path).endswith("b.md"):
            raise RuntimeError("boom")
        return real(path, **kwargs)

    monkeypatch.setattr(engine, "ingest_path", flaky)
    assert watcher.notify(sub)
    ticker.now += 2
    with caplog.at_level("ERROR"):
        watcher.process_due()
    assert paths(engine) == {str(sub / "a.md"), str(sub / "c.md")}
    assert any("b.md" in r.getMessage() for r in caplog.records)


def test_no_files_ingested_after_stop_is_requested(engine, tmp_path, monkeypatch):
    sub = tmp_path / "sub"
    sub.mkdir()
    for name in ("a.md", "b.md", "c.md"):
        (sub / name).write_text("text " + name)
    watcher, ticker = make(engine, tmp_path)
    real = engine.ingest_path
    seen: list[str] = []

    def stopping(path, **kwargs):
        seen.append(str(path))
        watcher.stop()
        return real(path, **kwargs)

    monkeypatch.setattr(engine, "ingest_path", stopping)
    watcher.notify(sub)
    ticker.now += 2
    watcher.process_due()
    assert seen == [str(sub / "a.md")]


def test_stop_with_a_stuck_worker_logs_and_returns(engine, tmp_path, monkeypatch, caplog):
    (tmp_path / "a.md").write_text("text")
    watcher = SourceWatcher(
        engine,
        [SourceConfig(path=str(tmp_path / "a.md"))],
        debounce_seconds=0.0,
        join_seconds=0.05,
    )
    entered = threading.Event()
    release = threading.Event()

    def slow(path, **kwargs):
        entered.set()
        release.wait(5)

    monkeypatch.setattr(engine, "ingest_path", slow)
    watcher.start()
    try:
        watcher.notify(tmp_path / "a.md")
        assert entered.wait(5)
        with caplog.at_level("WARNING"):
            watcher.stop()
        assert any("still running" in r.getMessage() for r in caplog.records)
    finally:
        release.set()
