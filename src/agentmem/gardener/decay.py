"""Confidence decay (F-8): archive claims that nobody has referenced for several half-lives.

The effective confidence of a claim is ``confidence * 0.5 ** (age / half_life)``, where the age
runs from ``last_referenced_at`` (from the first version's ``tx_from`` when it was never
referenced). The decayed value is never stored, so it does not compound between runs. A claim
below ``archive_below`` gets a new version with status ``archived``; nothing is deleted (ADR-0002).
"""

import threading
from collections.abc import Callable
from datetime import datetime
from typing import Any

from agentmem.clock import Clock
from agentmem.config import DecaySettings
from agentmem.models import Claim, ClaimStatus
from agentmem.store.base import Store

CAUSE = "decay"
_SECONDS_PER_DAY = 86400.0


def effective_confidence(
    claim: Claim, now: datetime, half_life_days: float, since: datetime
) -> float:
    """``claim.confidence`` decayed by the time between ``since`` and ``now``."""
    age_days = max((now - since).total_seconds(), 0.0) / _SECONDS_PER_DAY
    return claim.confidence * 0.5 ** (age_days / half_life_days)


def run(
    store: Store,
    settings: DecaySettings,
    clock: Clock,
    batch_size: int,
    stop: threading.Event,
    pause: Callable[[], None] = lambda: None,
) -> dict[str, Any]:
    """Archive the decayed claims; return the stats. Does nothing unless ``settings.enabled``."""
    stats: dict[str, Any] = {"enabled": settings.enabled, "examined": 0, "archived": 0}
    if not settings.enabled:
        return stats
    now = clock.now()
    after: str | None = None
    while not stop.is_set():
        batch = store.list_active_claims(after=after, limit=batch_size)
        if not batch:
            break
        after = batch[-1].version_id
        for claim in batch:
            stats["examined"] += 1
            since = claim.last_referenced_at or store.claim_history(claim.claim_id)[0].tx_from
            if effective_confidence(claim, now, settings.half_life_days, since) >= (
                settings.archive_below
            ):
                continue
            store.revise_claim(claim.version_id, {"status": ClaimStatus.ARCHIVED, "cause": CAUSE})
            stats["archived"] += 1
        pause()
    return stats
