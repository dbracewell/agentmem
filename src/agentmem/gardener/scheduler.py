"""The Gardener thread: runs the jobs on an interval, or when ingestion has been idle."""

import logging
import threading
from datetime import datetime

from agentmem.clock import Clock, SystemClock
from agentmem.gardener.jobs import JobContext, run_jobs
from agentmem.models import GardenerReport

logger = logging.getLogger(__name__)


class Gardener:
    """Call :meth:`tick` directly in tests; :meth:`start` calls it every ``poll_seconds``.

    Jobs run when ``interval_seconds`` have passed since the last run, or when something
    was reported with :meth:`notify_activity` since the last run and nothing has been for
    ``idle_seconds``.
    """

    def __init__(
        self, ctx: JobContext, *, clock: Clock | None = None, poll_seconds: float = 1.0
    ) -> None:
        self._ctx = ctx
        self._clock = clock or SystemClock()
        self._poll = poll_seconds
        self._stop = ctx.stop
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._last_run: datetime = self._clock.now()
        self._last_activity: datetime | None = None

    def notify_activity(self) -> None:
        """Record that ingestion or a query just happened."""
        with self._lock:
            self._last_activity = self._clock.now()

    def due(self) -> bool:
        settings = self._ctx.settings.gardener
        now = self._clock.now()
        with self._lock:
            if (now - self._last_run).total_seconds() >= settings.interval_seconds:
                return True
            activity = self._last_activity
            return (
                activity is not None
                and activity > self._last_run
                and (now - activity).total_seconds() >= settings.idle_seconds
            )

    def tick(self) -> GardenerReport | None:
        """Run all jobs if they are due; ``None`` if not (or if the Gardener is disabled)."""
        if self._ctx.settings.ablation.disable_gardener or not self.due():
            return None
        with self._lock:
            self._last_run = self._clock.now()
        try:
            return run_jobs(self._ctx)
        except Exception:
            logger.exception("gardener tick failed")
            return None

    def start(self) -> None:
        if self._ctx.settings.ablation.disable_gardener or self.running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="gardener", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(self._poll):
            self.tick()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def stop(self, timeout: float | None = 5.0) -> None:
        """Set the stop event and wait for the thread."""
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)
        self._thread = None
