"""The Gardener's job registry; every run is logged to ``gardener_runs`` (architecture §2, §7).

A job is a function of a :class:`JobContext` that returns its stats. It works in batches of
``settings.gardener.batch_size`` and calls ``ctx.yield_between_batches()`` between them, so that
ingestion and queries are not blocked for long. A job that raises is logged with its error
and does not stop the other jobs.
"""

import logging
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from agentmem.clock import Clock, SystemClock
from agentmem.config import Settings
from agentmem.embed.base import Embedder
from agentmem.extract.predicates import PredicateRegistry
from agentmem.gardener import communities, decay, dedup
from agentmem.gardener.contradictions import ContradictionResolver
from agentmem.llm.base import LLMClient
from agentmem.models import GardenerReport, GardenerRun
from agentmem.store.base import ClaimKey, Store

logger = logging.getLogger(__name__)

CONTRADICTION_SWEEP = "contradiction_sweep"
DEDUP = "dedup"
DECAY = "decay"
COMMUNITIES = "communities"


@dataclass
class JobContext:
    store: Store
    settings: Settings
    predicates: PredicateRegistry
    stop: threading.Event = field(default_factory=threading.Event)
    clock: Clock = field(default_factory=SystemClock)
    llm: LLMClient | None = None
    """The gardener-tier model; jobs that summarise are skipped without it."""
    embedder: Embedder | None = None

    @property
    def batch_size(self) -> int:
        return self.settings.gardener.batch_size

    def yield_between_batches(self) -> None:
        """Give other threads the store; returns early when ``stop`` is set."""
        self.stop.wait(0.001)


JobFunction = Callable[[JobContext], Mapping[str, Any]]


@dataclass(frozen=True)
class Job:
    name: str
    run: JobFunction
    description: str = ""


_REGISTRY: dict[str, Job] = {}


def register(job: Job) -> Job:
    """Add ``job`` to the registry, replacing a job of the same name."""
    _REGISTRY[job.name] = job
    return job


def job_names() -> list[str]:
    """The names of the registered jobs, in registration order."""
    return list(_REGISTRY)


def unknown_jobs(names: Sequence[str]) -> list[str]:
    return [name for name in names if name not in _REGISTRY]


def contradiction_sweep(ctx: JobContext) -> dict[str, Any]:
    """Resolve the contradictions of every claim that is not ``consolidated`` yet."""
    resolver = ContradictionResolver(
        ctx.store,
        ctx.predicates,
        review_margin=ctx.settings.gardener.review_margin,
        overwrite_only=ctx.settings.ablation.overwrite_only,
    )
    totals = {"keys": 0, "batches": 0, "corroborated": 0, "superseded": 0, "flagged": 0}
    seen: set[ClaimKey] = set()
    while not ctx.stop.is_set():
        keys = [
            key
            for key in ctx.store.list_unconsolidated_keys(limit=ctx.batch_size)
            if key not in seen
        ]
        if not keys:
            break
        seen.update(keys)
        report = resolver.resolve(keys)
        totals["keys"] += len(keys)
        totals["batches"] += 1
        totals["corroborated"] += report.corroborated
        totals["superseded"] += report.superseded
        totals["flagged"] += report.flagged
        ctx.yield_between_batches()
    return totals


register(
    Job(
        CONTRADICTION_SWEEP,
        contradiction_sweep,
        "resolve contradictions among claims that are not consolidated yet",
    )
)


def dedup_job(ctx: JobContext) -> dict[str, Any]:
    """Merge canonical entities of one type with near-identical names and close embeddings."""
    gardener = ctx.settings.gardener
    candidates = dedup.find_candidates(
        ctx.store,
        threshold=gardener.dedup_threshold,
        lexical_threshold=gardener.dedup_lexical_threshold,
        stop=ctx.stop,
    )
    stats = {"candidates": len(candidates), "merges": 0, "entities_merged": 0, "skipped": 0}
    for count, cand in enumerate(candidates, 1):
        if ctx.stop.is_set():
            break
        winner = ctx.store.get_entity(cand.winner)
        loser = ctx.store.get_entity(cand.loser)
        if winner is None or loser is None or winner.merged_into or loser.merged_into:
            stats["skipped"] += 1  # one of them was merged earlier in this run
            continue
        reason = f"dedup: cosine {cand.score:.3f}, name similarity {cand.lexical:.2f}"
        try:
            record = dedup.merge(
                ctx.store,
                cand.winner,
                [cand.loser],
                reason,
                cand.score,
                registry=ctx.predicates,
                overwrite_only=ctx.settings.ablation.overwrite_only,
            )
        except dedup.MergeError:
            stats["skipped"] += 1
            continue
        stats["merges"] += 1
        stats["entities_merged"] += len(record.loser_ids)
        if count % ctx.batch_size == 0:
            ctx.yield_between_batches()
    return stats


register(
    Job(
        DEDUP,
        dedup_job,
        "merge duplicate entities (same type, close embedding and name)",
    )
)


def decay_job(ctx: JobContext) -> dict[str, Any]:
    """Archive claims whose decayed confidence fell below ``archive_below`` (off by default)."""
    return decay.run(
        ctx.store,
        ctx.settings.decay,
        ctx.clock,
        ctx.batch_size,
        ctx.stop,
        ctx.yield_between_batches,
    )


register(
    Job(
        DECAY,
        decay_job,
        "archive unreferenced claims whose confidence decayed (disabled unless [decay] enabled)",
    )
)


def communities_job(ctx: JobContext) -> dict[str, Any]:
    """Detect communities and re-summarise those whose members or claims changed."""
    if ctx.llm is None or ctx.embedder is None:
        logger.info("communities: no gardener model or embedder, skipped")
        return {"skipped": 1}
    return communities.refresh(
        ctx.store, ctx.llm, ctx.embedder, clock=ctx.clock, stop=ctx.stop
    ).as_dict()


register(Job(COMMUNITIES, communities_job, "detect communities and refresh their summaries"))


def run_jobs(ctx: JobContext, names: Sequence[str] | None = None) -> GardenerReport:
    """Run the named jobs (all when ``names`` is ``None``), one ``gardener_runs`` row each.

    Raise ``ValueError`` for an unknown name before anything runs. Nothing runs when the
    ``disable_gardener`` ablation is set.
    """
    selected = list(_REGISTRY) if names is None else list(dict.fromkeys(names))
    missing = unknown_jobs(selected)
    if missing:
        raise ValueError(f"unknown gardener job(s): {', '.join(missing)}")
    if ctx.settings.ablation.disable_gardener:
        logger.info("gardener disabled: no jobs run")
        return GardenerReport()
    report = GardenerReport()
    for name in selected:
        if ctx.stop.is_set():
            break
        report.runs.append(_run_one(ctx, _REGISTRY[name]))
    return report


def _run_one(ctx: JobContext, job: Job) -> GardenerRun:
    run = ctx.store.start_run(job.name)
    started = time.monotonic()
    stats: dict[str, Any]
    error: str | None = None
    try:
        stats = dict(job.run(ctx))
    except Exception as exc:
        logger.exception("gardener job %s failed", job.name)
        stats, error = {}, f"{type(exc).__name__}: {exc}"
    stats["seconds"] = round(time.monotonic() - started, 3)
    return ctx.store.finish_run(run.run_id, stats, error)
