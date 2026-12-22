"""``summary.json``, computed from the files of a run directory only (architecture §13.1)."""

from collections import Counter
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
    verdicts = [Verdict(line["verdict"]) for line in answered]
    judged = metrics.judge_accuracy(verdicts)
    updates = metrics.judge_accuracy(
        Verdict(line["verdict"]) for line in answered if line["tests_update"]
    )
    f1_scores = [line["token_f1"] for line in answered]
    exact = [line["exact_match"] for line in answered]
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
        "token_f1": sum(f1_scores) / len(f1_scores) if f1_scores else None,
        "exact_match": sum(exact) / len(exact) if exact else None,
        "latency_p95_seconds": metrics.p95_latency([line["latency_seconds"] for line in answered]),
        "throughput_items_per_second": (
            None if seconds is None else metrics.throughput(len(lines), seconds)
        ),
        "vram_mib": manifest.get("vram_mib"),
        "grouped_by_corpus": any(line.get("group") is not None for line in lines),
        "resets": len(ingests),
        "ingests": sum(1 for record in ingests if record["ingested"]),
        "ingest_seconds": sum((record["seconds"] for record in ingests), 0.0),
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
