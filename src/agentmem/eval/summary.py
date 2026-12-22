"""``summary.json``, computed from the files of a run directory only (architecture §13.1)."""

import statistics
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from agentmem.eval import metrics
from agentmem.eval.runs import RunDir
from agentmem.eval.types import Verdict


def summarize(run: RunDir) -> dict[str, Any]:
    """The summary of ``run``; it can be computed again at any time."""
    manifest = run.read_manifest()
    lines = run.read_results()
    ingests = run.read_ingests()
    answered = [line for line in lines if line["error"] is None]
    judged = metrics.judge_accuracy(_verdicts(answered))
    updates = metrics.judge_accuracy(_verdicts(line for line in answered if line["tests_update"]))
    exact = [line["exact_match"] for line in answered]
    latencies = [line["latency_seconds"] for line in answered]
    seconds = manifest.get("seconds")
    summary: dict[str, Any] = {
        "benchmark": manifest["benchmark"],
        "system": manifest["system"],
        "items": len(lines),
        "answered": len(answered),
        "errors": len(lines) - len(answered),
        "judge_accuracy": judged.accuracy,
        "judge_correct": judged.correct,
        "judge_judged": judged.judged,
        "judge_unparseable": judged.unparseable,
        "contradiction_accuracy": updates.accuracy,
        "contradiction_judged": updates.judged,
        "token_f1": _mean_f1(answered),
        "exact_match": sum(exact) / len(exact) if exact else None,
        "latency_p50_seconds": statistics.median(latencies) if latencies else None,
        "latency_p95_seconds": metrics.p95_latency(latencies),
        "throughput_items_per_second": (
            None if seconds is None else metrics.throughput(len(lines), seconds)
        ),
        "vram_mib": manifest.get("vram_mib"),
        "grouped_by_corpus": any(line.get("group") is not None for line in lines),
        "resets": len(ingests),
        "ingests": sum(1 for record in ingests if record["ingested"]),
        "ingest_seconds": sum((record["seconds"] for record in ingests), 0.0),
        "judge_errors": _judge_errors(lines),
        "unjudged": sum(1 for line in answered if line["verdict"] is None),
        "by_query_type": _breakdown(lines, lambda line: line["query_type"]),
        "by_category": _breakdown(lines, lambda line: line.get("category")),
        "extraction_failure_rate": _extraction_failure_rate(ingests),
        "compression_ratio": _compression_ratio(ingests),
        "usage": _usage(ingests, lines),
    }
    for key in ("extraction_chunks", "extraction_failed"):
        if any(key in record for record in ingests):
            summary[key] = sum(record.get(key, 0) for record in ingests)
    if any("diagnosis" in line for line in lines):
        stages = Counter(
            line["diagnosis"]["stage"] for line in lines if line.get("diagnosis") is not None
        )
        summary["diagnosis_stages"] = dict(stages)
    if any("source_fallback" in line for line in lines):
        summary["source_fallback_answers"] = sum(
            1 for line in lines if line.get("source_fallback") is True
        )
    return summary


def _verdicts(lines: Iterable[Mapping[str, Any]]) -> list[Verdict]:
    """The verdicts of the lines that have one."""
    return [Verdict(line["verdict"]) for line in lines if line["verdict"] is not None]


def _mean_f1(answered: list[dict[str, Any]]) -> float | None:
    scores = [line["token_f1"] for line in answered]
    return sum(scores) / len(scores) if scores else None


def _judge_errors(lines: Iterable[Mapping[str, Any]]) -> int:
    return sum(1 for line in lines if line.get("judge_error") is not None)


def _breakdown(
    lines: list[dict[str, Any]], value_of: Callable[[dict[str, Any]], str | None]
) -> dict[str, dict[str, Any]]:
    """The scores of the lines of each value; a line without a value is in none."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for line in lines:
        value = value_of(line)
        if value is not None:
            groups.setdefault(value, []).append(line)
    result: dict[str, dict[str, Any]] = {}
    for value, group in sorted(groups.items()):
        answered = [line for line in group if line["error"] is None]
        judged = metrics.judge_accuracy(_verdicts(answered))
        result[value] = {
            "items": len(group),
            "answered": len(answered),
            "judged": judged.judged,
            "unparseable": judged.unparseable,
            "errors": len(group) - len(answered),
            "judge_errors": _judge_errors(group),
            "judge_accuracy": judged.accuracy,
            "token_f1": _mean_f1(answered),
        }
    return result


def _extraction_failure_rate(ingests: list[dict[str, Any]]) -> float | None:
    """Failed extraction pieces over all pieces; ``None`` if the system counts none."""
    chunks = sum(record.get("extraction_chunks", 0) for record in ingests)
    failed = sum(record.get("extraction_failed", 0) for record in ingests)
    return failed / chunks if chunks else None


def _compression_ratio(ingests: list[dict[str, Any]]) -> float | None:
    """All entities and claims over the canonical entities and active claims, over all ingests.

    Above 1 means that merging and supersession made the graph smaller. ``None`` without graph
    stats or for an empty graph.
    """
    graphs = [record["graph_stats"] for record in ingests if "graph_stats" in record]
    before = sum(g["entities"] + g["merged_entities"] + g["claims"] for g in graphs)
    after = sum(g["entities"] + g["active_claims"] for g in graphs)
    return before / after if after else None


def _usage(
    ingests: list[dict[str, Any]], lines: list[dict[str, Any]]
) -> dict[str, dict[str, dict[str, int]]] | None:
    """Calls and tokens per phase and task; ``None`` if the system reports no usage."""
    phases = {"ingest": ingests, "answer": lines}
    if all(record.get("usage") is None for records in phases.values() for record in records):
        return None
    result: dict[str, dict[str, dict[str, int]]] = {}
    for phase, records in phases.items():
        tasks: dict[str, Counter[str]] = {}
        for record in records:
            for task, counts in (record.get("usage") or {}).items():
                tasks.setdefault(task, Counter()).update(counts)
        result[phase] = {task: dict(counts) for task, counts in sorted(tasks.items())}
    return result
