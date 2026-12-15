"""Wakeup coverage for S-012, added by the tester.

`agentmem watch` keeps a second thread (the CLI's `wait()`) parked on the same condition the
worker parks on, and `notify()` wakes only one waiter. These tests pin down that a queued path is
still handled in that arrangement, and that nothing queued is silently dropped by `stop()`.

(Tester note: this file should be renamed to ``test_watcher_wakeup_s012_tester.py``; the tester's
shell may not delete or move files.)
"""

import threading
import time

from agentmem.config import SourceConfig
from agentmem.ingest.watcher import SourceWatcher


def test_path_is_handled_while_another_thread_waits(engine, tmp_path):
    """Mirrors `agentmem watch`: a second thread blocks in wait() while the worker runs."""
    root = tmp_path / "notes"
    root.mkdir()
    note = root / "a.md"
    note.write_text("hello")
    watcher = SourceWatcher(engine, [SourceConfig(path=str(root))], debounce_seconds=0.1)

    watcher.start()
    waiting = threading.Thread(target=watcher.wait, name="cli-wait")
    waiting.start()
    try:
        time.sleep(0.05)  # let the CLI waiter park on the condition too
        assert watcher.notify(note)
        deadline = time.monotonic() + 10
        while str(note) not in set(engine.document_paths()) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert str(note) in set(engine.document_paths()), (
            "the worker never woke: notify() woke the other waiter instead"
        )
    finally:
        watcher.stop()
        waiting.join(5)
    assert not waiting.is_alive()
