"""The benchmark harness (F-13): one benchmark against one ``MemorySystem``.

A run writes a run directory (``agentmem.eval.runs``): the result lines and the ingests as it
goes, the manifest at the start and the end, and the summary computed from those files. A failure
on one item is recorded in its line and the run continues; the judge's ``LLMError`` counts as
such a failure.

A system may also offer ``ingest_stats()``, ``graph_stats()``, ``usage()`` and ``explain()``;
they are found with ``getattr`` and are not part of ``MemorySystem``.
"""

import hashlib
import json
import logging
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from itertools import chain, islice
from pathlib import Path
from typing import Any, Protocol

from agentmem.config import Settings, git_dirty, manifest_dict, model_endpoints
from agentmem.embed.factory import create_embedder
from agentmem.eval import metrics
from agentmem.eval.baselines.agentmem_adapter import AgentMemSystem
from agentmem.eval.baselines.base import MemorySystem
from agentmem.eval.baselines.vector_rag import VectorRAG
from agentmem.eval.datasets import _common, drift, graphrag_bench, locomo, longmemeval
from agentmem.eval.datasets.errors import clean
from agentmem.eval.judge import create_judge
from agentmem.eval.runs import RunDir
from agentmem.eval.summary import summarize
from agentmem.eval.types import BenchItem, Verdict
from agentmem.llm.openai_compat import OpenAICompatibleClient
from agentmem.llm.routing import ModelRouter
from agentmem.llm.usage import Usage

logger = logging.getLogger(__name__)

DRIFT_CORPUS = Path("eval") / "corpora" / "drift"
DEFAULT_OUT = Path("eval") / "runs"
_MAX_ERROR = 300


class EvalError(Exception):
    """The run cannot start or go on: unknown system, or a dataset that breaks the group rule."""


class Judge(Protocol):
    @property
    def model_id(self) -> str: ...

    def judge(self, question: str, gold_answer: str, prediction: str) -> Verdict: ...


Loader = Callable[[Path | None, int | None], Iterator[BenchItem]]


def _loader(module: Any, default: Path) -> Loader:
    def load(path: Path | None, limit: int | None) -> Iterator[BenchItem]:
        result: Iterator[BenchItem] = module.load(path or default, limit)
        return result

    return load


BENCHMARKS: dict[str, Loader] = {
    "longmemeval": _loader(longmemeval, longmemeval.DEFAULT_PATH),
    "locomo": _loader(locomo, locomo.DEFAULT_PATH),
    "graphrag-bench": _loader(graphrag_bench, _common.DATA_DIR / "graphrag_bench"),
    "drift": _loader(drift, DRIFT_CORPUS),
}


DOWNLOAD_HINTS = {
    "graphrag-bench": (
        "Download it with: uv run python -c "
        '"from agentmem.eval.datasets import graphrag_bench; graphrag_bench.download()"'
    ),
    "drift": "The corpus ships in eval/corpora/drift; pass --data DIR for another one.",
}
"""Download hints for loaders whose own errors do not carry one."""


def load_items(
    benchmark: str, path: Path | None = None, limit: int | None = None
) -> Iterator[BenchItem]:
    """The items of ``benchmark``; ``path`` replaces the default dataset location."""
    if benchmark not in BENCHMARKS:
        raise EvalError(f"unknown benchmark {clean(benchmark)!r}")
    return BENCHMARKS[benchmark](path, limit)


def create_system(settings: Settings) -> MemorySystem:
    """The memory system that ``settings.eval.system`` selects."""
    if settings.eval.system == "vector_rag":
        return VectorRAG(
            create_embedder(settings),
            OpenAICompatibleClient(settings.models.synthesis),
            ingest_settings=settings.ingest,
            top_k=settings.eval.top_k,
            context_max_chars=settings.query.context_max_chars,
        )
    if settings.eval.system == "agentmem":
        return AgentMemSystem(
            settings, create_embedder(settings), ModelRouter.from_settings(settings)
        )
    raise EvalError(f"the {settings.eval.system!r} system is not available yet")


@dataclass(frozen=True)
class RunResult:
    out: Path
    summary: dict[str, Any]


def run_benchmark(
    benchmark: str,
    items: Iterable[BenchItem],
    system: MemorySystem,
    judge: Judge,
    settings: Settings,
    out: Path,
    *,
    limit: int | None = None,
    system_name: str | None = None,
    selection: Mapping[str, Any] | None = None,
    held_out: bool | None = None,
) -> RunResult:
    """Run ``items`` (at most ``limit``) through ``system`` and write the results into ``out``.

    Consecutive items with one ``group`` share one reset and ingest; an item without a group gets
    its own. Items of one group with different inputs raise ``EvalError``. ``selection`` and
    ``held_out`` say how ``items`` were chosen (``agentmem.eval.selection``) and are recorded in
    the manifest.
    """
    if limit is not None and limit < 0:
        raise ValueError("limit must not be negative")
    started = datetime.now(UTC)
    started_clock = time.perf_counter()
    iterator = iter(items)
    # A dataset that cannot be read is reported before anything is written.
    first = next(iterator, None)
    stream = iter(()) if first is None else chain([first], iterator)
    capped: Iterable[BenchItem] = stream if limit is None else islice(stream, limit)

    run = RunDir(out)
    manifest: dict[str, Any] = {
        "benchmark": benchmark,
        "system": system_name or settings.eval.system,
        "limit": limit,
        "selection": None if selection is None else dict(selection),
        "held_out": held_out,
        "status": "running",
        "started_at": started.isoformat(),
        "seconds": None,
        "git_dirty": git_dirty(),
        **manifest_dict(settings, {"judge": judge.model_id}),
        "model_endpoints": model_endpoints(settings),
    }
    run.start(manifest)
    try:
        _run_items(run, benchmark, capped, system, judge)
        run.order_results()
        manifest.update(
            status="complete",
            seconds=time.perf_counter() - started_clock,
            vram_mib=metrics.probe_vram(),
        )
        run.write_manifest(manifest)
    except BaseException:
        manifest.update(status="incomplete", seconds=time.perf_counter() - started_clock)
        try:
            run.write_manifest(manifest)
        except OSError:
            # The error that stopped the run is the one to report.
            logger.warning("could not mark the run as incomplete", exc_info=True)
        raise
    summary = summarize(run)
    run.write_summary(summary)
    return RunResult(out, summary)


def _run_items(
    run: RunDir,
    benchmark: str,
    items: Iterable[BenchItem],
    system: MemorySystem,
    judge: Judge,
) -> None:
    """Answer ``items`` in order, writing each line and each ingest into ``run`` as it happens."""
    digests: dict[str, str] = {}
    previous: BenchItem | None = None
    digest = ""
    failure: Exception | None = None
    for index, item in enumerate(items):
        same_group = (
            previous is not None and item.group is not None and item.group == previous.group
        )
        # Inputs can be large, so they are hashed again only when they change.
        if previous is None or item.inputs != previous.inputs:
            digest = _digest([entry.model_dump(mode="json") for entry in item.inputs])
        if item.group is not None and digests.setdefault(item.group, digest) != digest:
            raise EvalError(f"items of group {clean(item.group)!r} have different inputs")
        if not same_group:
            failure = _prepare(run, system, item)
        previous = item
        cluster = item.group or (benchmark if benchmark == "drift" else item.item_id)
        identity = {
            "item_id": item.item_id,
            "index": index,
            "item_hash": _digest(
                [
                    item.question,
                    item.gold_answer,
                    None if item.as_of is None else item.as_of.isoformat(),
                    digest,
                ]
            ),
            "group": item.group,
            "cluster": cluster,
            "category": item.category,
        }
        run.append_result(_run_item(item, identity, system, judge, failure))


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def _ingest_stats(system: MemorySystem) -> Mapping[str, int]:
    stats = getattr(system, "ingest_stats", None)
    return dict(stats()) if callable(stats) else {}


def _prepare(run: RunDir, system: MemorySystem, item: BenchItem) -> Exception | None:
    """Reset ``system``, ingest the inputs of ``item`` and record that; the error if it failed."""
    before = _ingest_stats(system)
    used_before = _usage(system)
    failure: Exception | None = None
    ingested = False
    begun = time.perf_counter()
    try:
        system.reset()
        ingested = True
        system.ingest(item.inputs)
    except Exception as error:
        logger.debug("ingest failed", exc_info=True)
        failure = error
    seconds = time.perf_counter() - begun
    record: dict[str, Any] = {
        "group": item.group,
        "item_id": item.item_id if item.group is None else None,
        "ingested": ingested,
        "seconds": seconds,
        "error": None if failure is None else _describe(failure),
    }
    used = _used_since(system, used_before)
    if used is not None:
        record["usage"] = used
    # A failed ingest may have stopped before consolidation, so its graph does not count.
    graph = _graph_stats(system) if failure is None else None
    if graph is not None:
        record["graph_stats"] = graph
    # The system counts over its whole life; the line holds what this ingest added.
    for key, total in _ingest_stats(system).items():
        record.setdefault(key, total - before.get(key, 0))
    run.append_ingest(record)
    return failure


def _graph_stats(system: MemorySystem) -> dict[str, int] | None:
    """The system's graph size now, or ``None`` if it has no graph or cannot tell."""
    stats = getattr(system, "graph_stats", None)
    if not callable(stats):
        return None
    try:
        graph: dict[str, int] = stats().model_dump()
    except Exception:
        logger.warning("graph_stats failed", exc_info=True)
        return None
    return graph


def _usage(system: MemorySystem) -> Mapping[str, Usage] | None:
    """What the system's models have used so far per task, or ``None`` if it cannot tell."""
    usage = getattr(system, "usage", None)
    if not callable(usage):
        return None
    try:
        return dict(usage())
    except Exception:
        logger.warning("usage failed", exc_info=True)
        return None


def _used_since(
    system: MemorySystem, before: Mapping[str, Usage] | None
) -> dict[str, dict[str, int]] | None:
    """Calls and tokens per task since ``before``; tasks that made no call are left out."""
    after = None if before is None else _usage(system)
    if before is None or after is None:
        return None
    result: dict[str, dict[str, int]] = {}
    for task, total in after.items():
        counts = asdict(total - before.get(task, Usage()))
        del counts["model_replies"]
        if any(counts.values()):
            result[str(task)] = counts
    return result


def _describe(error: Exception) -> str:
    # The class name and a bounded message: model errors are already free of secrets.
    return clean(f"{type(error).__name__}: {error}", _MAX_ERROR)


def _run_item(
    item: BenchItem,
    identity: Mapping[str, Any],
    system: MemorySystem,
    judge: Judge,
    failure: Exception | None,
) -> dict[str, Any]:
    line: dict[str, Any] = {
        **identity,
        "question": item.question,
        "gold_answer": item.gold_answer,
        "query_type": str(item.query_type),
        "tests_update": item.tests_update,
        "prediction": None,
        "verdict": None,
        "token_f1": None,
        "exact_match": None,
        "latency_seconds": None,
        "usage": None,
        "error": None,
        "judge_error": None,
    }
    try:
        if failure is not None:
            raise failure
        used_before = _usage(system)
        try:
            begun = time.perf_counter()
            prediction = system.answer(item.question, item.as_of)
            latency = time.perf_counter() - begun
        finally:
            # A failed answer call is counted too.
            line["usage"] = _used_since(system, used_before)
        line["prediction"] = prediction
        try:
            line["verdict"] = str(judge.judge(item.question, item.gold_answer, prediction))
        except Exception as error:
            line["judge_error"] = _describe(error)
            raise
        line["token_f1"] = metrics.token_f1(prediction, item.gold_answer)
        line["exact_match"] = metrics.exact_match(prediction, item.gold_answer)
        line["latency_seconds"] = latency
        _explain(system, item, line)
    except Exception as error:
        logger.debug("item %s failed", item.item_id, exc_info=True)
        line.update(
            prediction=None,
            verdict=None,
            token_f1=None,
            exact_match=None,
            latency_seconds=None,
            error=_describe(error),
        )
    return line


def _explain(system: MemorySystem, item: BenchItem, line: dict[str, Any]) -> None:
    """Merge the keys of the system's optional ``explain`` into ``line``.

    A failure is logged and gives ``"diagnosis": null``; it never turns the item into an error.
    """
    explain = getattr(system, "explain", None)
    if not callable(explain):
        return
    try:
        extra = explain(item.gold_answer)
    except Exception:
        logger.warning("explain failed for item %s", item.item_id, exc_info=True)
        line["diagnosis"] = None
        return
    for key, value in dict(extra).items():
        if key not in line:
            line[key] = value


__all__ = [
    "BENCHMARKS",
    "DEFAULT_OUT",
    "EvalError",
    "Judge",
    "RunResult",
    "create_judge",
    "create_system",
    "load_items",
    "run_benchmark",
]
