"""The benchmark harness (F-13): one benchmark against one ``MemorySystem``.

A run writes three things into the output directory: ``results/<benchmark>.jsonl`` (one line per
item, written as the run goes), ``summary.json`` and ``manifest.json`` (the configuration that
the run used, from ``manifest_dict``). A failure on one item is recorded in its line and the run
continues; the judge's ``LLMError`` counts as such a failure.
"""

import json
import logging
import os
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import chain, islice
from pathlib import Path
from typing import Any, Protocol

from agentmem.config import Settings, manifest_dict, model_endpoints
from agentmem.embed.factory import create_embedder
from agentmem.eval import metrics
from agentmem.eval.baselines.agentmem_adapter import AgentMemSystem
from agentmem.eval.baselines.base import MemorySystem
from agentmem.eval.baselines.vector_rag import VectorRAG
from agentmem.eval.datasets import _common, drift, graphrag_bench, locomo, longmemeval
from agentmem.eval.datasets.errors import clean
from agentmem.eval.judge import create_judge
from agentmem.eval.types import BenchInput, BenchItem, Verdict
from agentmem.llm.openai_compat import OpenAICompatibleClient
from agentmem.llm.routing import ModelRouter

logger = logging.getLogger(__name__)

DRIFT_CORPUS = Path("eval") / "corpora" / "drift"
DEFAULT_OUT = Path("eval") / "runs"
_MAX_ERROR = 300
GROUPED_BENCHMARKS = frozenset({"graphrag-bench"})
"""Benchmarks whose items carry a shared corpus: ingested once per corpus, not per item."""


class EvalError(Exception):
    """The run cannot start: unknown system, or a system that is not available yet."""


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
) -> RunResult:
    """Run ``items`` (at most ``limit``) through ``system`` and write the results into ``out``."""
    if limit is not None and limit < 0:
        raise ValueError("limit must not be negative")
    started = datetime.now(UTC)
    started_clock = time.perf_counter()
    iterator = iter(items)
    # A dataset that cannot be read is reported before anything is written.
    first = next(iterator, None)
    stream = iter(()) if first is None else chain([first], iterator)

    results_dir = out / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    verdicts: list[tuple[BenchItem, Verdict]] = []
    f1_scores: list[float] = []
    exact: list[bool] = []
    latencies: list[float] = []
    lines: list[dict[str, Any]] = []
    errors = 0
    processed = 0
    ingest = _IngestStats()
    capped: Iterable[BenchItem] = stream if limit is None else islice(stream, limit)
    with _open_private(results_dir / f"{benchmark}.jsonl") as file:
        for item, line in _answered(benchmark, capped, system, judge, ingest):
            processed += 1
            lines.append(line)
            if line["error"] is not None:
                errors += 1
            else:
                verdict = Verdict(line["verdict"])
                verdicts.append((item, verdict))
                f1_scores.append(line["token_f1"])
                exact.append(line["exact_match"])
                latencies.append(line["latency_seconds"])
            file.write(json.dumps(line, ensure_ascii=False) + "\n")
            file.flush()
    seconds = time.perf_counter() - started_clock

    judged = metrics.judge_accuracy(verdict for _, verdict in verdicts)
    updates = metrics.contradiction_accuracy(verdicts)
    summary: dict[str, Any] = {
        "benchmark": benchmark,
        "system": system_name or settings.eval.system,
        "items": processed,
        "answered": len(verdicts),
        "errors": errors,
        "judge_accuracy": judged.accuracy,
        "judge_correct": judged.correct,
        "judge_judged": judged.judged,
        "judge_unparseable": judged.unparseable,
        "contradiction_accuracy": updates.accuracy,
        "contradiction_judged": updates.judged,
        "token_f1": sum(f1_scores) / len(f1_scores) if f1_scores else None,
        "exact_match": sum(exact) / len(exact) if exact else None,
        "latency_p95_seconds": metrics.p95_latency(latencies),
        "throughput_items_per_second": metrics.throughput(processed, seconds),
        "vram_mib": metrics.probe_vram(),
        "grouped_by_corpus": benchmark in GROUPED_BENCHMARKS,
        "resets": ingest.resets,
        "ingests": ingest.ingests,
        "ingest_seconds": ingest.seconds,
    }
    stats_method = getattr(system, "ingest_stats", None)
    if callable(stats_method):
        summary.update(stats_method())
    if any("diagnosis" in line for line in lines):
        stages = Counter(
            line["diagnosis"]["stage"] for line in lines if line.get("diagnosis") is not None
        )
        summary["diagnosis_stages"] = dict(stages)
    if any("source_fallback" in line for line in lines):
        summary["source_fallback_answers"] = sum(
            1 for line in lines if line.get("source_fallback") is True
        )
    manifest = {
        "benchmark": benchmark,
        "system": summary["system"],
        "limit": limit,
        "started_at": started.isoformat(),
        "seconds": seconds,
        **manifest_dict(settings, {"judge": judge.model_id}),
        "model_endpoints": model_endpoints(settings),
    }
    _write_json(out / "summary.json", summary)
    _write_json(out / "manifest.json", manifest)
    return RunResult(out, summary)


@dataclass
class _IngestStats:
    resets: int = 0
    ingests: int = 0
    seconds: float = 0.0


def _answered(
    benchmark: str,
    items: Iterable[BenchItem],
    system: MemorySystem,
    judge: Judge,
    stats: _IngestStats,
) -> Iterator[tuple[BenchItem, dict[str, Any]]]:
    """Each item with its result line, in the order of ``items``.

    GraphRAG-Bench items share their corpus, so those are grouped: the system is reset and given
    each corpus once, and the lines come out only when every item has been answered. Other
    benchmarks reset and ingest per item and stream.
    """
    if benchmark not in GROUPED_BENCHMARKS:
        for item in items:
            yield item, _run_item(item, system, judge, stats)
        return
    ordered = list(items)
    groups: dict[tuple[BenchInput, ...], list[int]] = {}
    for index, item in enumerate(ordered):
        groups.setdefault(item.inputs, []).append(index)
    lines: dict[int, dict[str, Any]] = {}
    for inputs, indexes in groups.items():
        error = _prepare(system, inputs, stats)
        for index in indexes:
            lines[index] = _run_item(
                ordered[index], system, judge, stats, prepared=True, error=error
            )
    for index, item in enumerate(ordered):
        yield item, lines[index]


def _prepare(
    system: MemorySystem, inputs: tuple[BenchInput, ...], stats: _IngestStats
) -> Exception | None:
    """Reset ``system`` and ingest ``inputs``; the error if that failed."""
    begun = time.perf_counter()
    try:
        stats.resets += 1
        system.reset()
        stats.ingests += 1
        system.ingest(inputs)
    except Exception as error:
        logger.debug("ingest failed", exc_info=True)
        return error
    finally:
        stats.seconds += time.perf_counter() - begun
    return None


def _run_item(
    item: BenchItem,
    system: MemorySystem,
    judge: Judge,
    stats: _IngestStats,
    *,
    prepared: bool = False,
    error: Exception | None = None,
) -> dict[str, Any]:
    line: dict[str, Any] = {
        "item_id": item.item_id,
        "question": item.question,
        "gold_answer": item.gold_answer,
        "query_type": str(item.query_type),
        "tests_update": item.tests_update,
        "prediction": None,
        "verdict": None,
        "token_f1": None,
        "exact_match": None,
        "latency_seconds": None,
        "error": None,
    }
    try:
        begun = time.perf_counter()
        if error is not None:
            raise error
        if not prepared:
            failure = _prepare(system, item.inputs, stats)
            if failure is not None:
                raise failure
        prediction = system.answer(item.question, item.as_of)
        latency = time.perf_counter() - begun
        line["prediction"] = prediction
        line["verdict"] = str(judge.judge(item.question, item.gold_answer, prediction))
        line["token_f1"] = metrics.token_f1(prediction, item.gold_answer)
        line["exact_match"] = metrics.exact_match(prediction, item.gold_answer)
        line["latency_seconds"] = latency
        _explain(system, item, line)
    except Exception as error:
        logger.debug("item %s failed", item.item_id, exc_info=True)
        # The class name and a bounded message: model errors are already free of secrets.
        line.update(
            prediction=None,
            verdict=None,
            token_f1=None,
            exact_match=None,
            latency_seconds=None,
            error=clean(f"{type(error).__name__}: {error}", _MAX_ERROR),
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


def _open_private(path: Path) -> Any:
    if path.is_symlink():
        raise OSError(f"refusing to write through the symbolic link {path}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    handle = os.open(path, flags, 0o644)
    return os.fdopen(handle, "w", encoding="utf-8")


def _write_json(path: Path, data: Mapping[str, Any]) -> None:
    with _open_private(path) as file:
        json.dump(data, file, indent=2, ensure_ascii=False)
        file.write("\n")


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
