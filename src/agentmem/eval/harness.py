"""The benchmark harness (F-13): one benchmark against one ``MemorySystem``.

A run writes a run directory (``agentmem.eval.runs``): the result lines and the ingests as it
goes, the manifest at the start and the end, and the summary computed from those files. A failure
on one item is recorded in its line and the run continues. A judge failure only leaves the answer
without a verdict (``agentmem.eval.judging``), and a run without a judge gives none. When a
remote judge may not be called any more, the other questions are still answered and the run is
left ``incomplete``.

A directory that already holds a run is left alone unless the new run resumes or overwrites it
(ADR-0016 §4-5). A resumed run keeps the answered questions and asks the others again.

A system may also offer ``ingest_stats()``, ``graph_stats()``, ``usage()`` and ``explain()``;
they are found with ``getattr`` and are not part of ``MemorySystem``.
"""

import logging
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from itertools import chain, islice
from pathlib import Path
from typing import Any

from agentmem.config import Settings, git_dirty, git_sha, manifest_dict, model_endpoints
from agentmem.embed.factory import create_embedder
from agentmem.eval import metrics
from agentmem.eval.baselines.agentmem_adapter import AgentMemSystem
from agentmem.eval.baselines.base import MemorySystem
from agentmem.eval.baselines.vector_rag import VectorRAG
from agentmem.eval.datasets import _common, drift, graphrag_bench, locomo, longmemeval
from agentmem.eval.datasets.errors import clean
from agentmem.eval.judge import create_judge
from agentmem.eval.judging import (
    Budget,
    Judge,
    JudgingStopped,
    judge_budget,
    judge_identity,
    judge_lines,
    mark_judging_stopped,
)
from agentmem.eval.runs import RunDir
from agentmem.eval.selection import ItemHasher, Question, identify, questions_hash
from agentmem.eval.summary import summarize
from agentmem.eval.types import BenchItem
from agentmem.llm.openai_compat import OpenAICompatibleClient
from agentmem.llm.routing import ModelRouter
from agentmem.llm.usage import Usage

logger = logging.getLogger(__name__)

DRIFT_CORPUS = Path("eval") / "corpora" / "drift"
DEFAULT_OUT = Path("eval") / "runs"
_MAX_ERROR = 300


class EvalError(Exception):
    """The run cannot start or go on: unknown system, or a dataset that breaks the group rule."""


class RunRefused(EvalError):
    """The output directory cannot take this run: a usage error."""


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
    judging_stopped: JudgingStopped | None = None


def default_out(benchmark: str, system: str) -> Path:
    """A new directory for each run, named after what runs and when."""
    return DEFAULT_OUT / f"{benchmark}-{system}-{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}"


@dataclass
class _Judging:
    """The judge of a run, and why it is no longer called, if so."""

    judge: Judge
    budget: Budget | None
    run: str
    stopped: JudgingStopped | None = None

    def grade(self, line: dict[str, Any]) -> None:
        if self.stopped is not None:
            return
        try:
            judge_lines(self.judge, [line], budget=self.budget, run=self.run)
        except JudgingStopped as stop:
            logger.warning("%s; the other answers are not judged", stop)
            self.stopped = stop


@dataclass(frozen=True)
class Resumption:
    """The earlier run that is resumed."""

    manifest: Mapping[str, Any]
    lines: Mapping[int, Mapping[str, Any]]
    """Its result lines by ``index``."""

    def judged_by_another(self, settings: Settings) -> bool:
        """Whether it has verdicts that the judge of ``settings`` did not give."""
        return _has_verdicts(self.lines) and self.manifest.get("judge") != judge_identity(settings)


def _has_verdicts(lines: Mapping[int, Mapping[str, Any]]) -> bool:
    return any(line.get("verdict") is not None for line in lines.values())


def check_output(
    out: Path,
    benchmark: str,
    settings: Settings,
    *,
    questions: Sequence[Question] | None,
    limit: int | None = None,
    system_name: str | None = None,
    selection: Mapping[str, Any] | None = None,
    resume: bool = False,
    overwrite: bool = False,
) -> Resumption | None:
    """Check that ``out`` can take this run, changing nothing; what is resumed, if anything.

    Raises ``RunRefused`` if it cannot, and ``OSError`` for a symbolic link.
    """
    if resume and overwrite:
        raise ValueError("a run is either resumed or overwritten")
    run = RunDir(out)
    run.check_links(benchmark)
    if not resume:
        if not overwrite and run.holds_run():
            raise RunRefused(
                f"{out} already holds a run; pass --resume to continue it or --overwrite to "
                "replace it"
            )
        return None
    if not run.manifest_path.exists():
        raise RunRefused(f"there is no run to resume in {out}")
    damaged = RunRefused(f"cannot resume {out}: its files are damaged")
    try:
        manifest = run.read_manifest()
    except ValueError:
        raise damaged from None
    if not isinstance(manifest, dict):
        raise damaged
    identity = _identity(benchmark, settings, system_name, selection, limit, questions)
    differences = _differences(manifest, identity)
    if differences:
        raise RunRefused(f"cannot resume {out}: the run differs in {', '.join(differences)}")
    lines: dict[int, Mapping[str, Any]] = {}
    try:
        if run.results_path(benchmark).exists():
            for line in run.read_results():
                index = line["index"]
                key = (line["item_id"], line["item_hash"])
                line["error"]  # every line says whether its question was answered
                if not isinstance(index, int) or index < 0 or index in lines:
                    raise damaged
                if questions is not None and (
                    index >= len(questions) or tuple(questions[index]) != key
                ):
                    raise _mismatch(out, key[0])
                lines[index] = line
        if run.ingests_path.exists():
            run.read_ingests()
    except (ValueError, KeyError, TypeError):
        raise damaged from None
    return Resumption(manifest, lines)


def _mismatch(out: Path, item_id: object) -> RunRefused:
    return RunRefused(
        f"cannot resume {out}: item_hash of the line for question {clean(str(item_id))!r} "
        "does not match the dataset"
    )


def _identity(
    benchmark: str,
    settings: Settings,
    system_name: str | None,
    selection: Mapping[str, Any] | None,
    limit: int | None,
    questions: Sequence[Question] | None,
) -> dict[str, Any]:
    """The manifest fields that a resumed run must share with the run it resumes."""
    return {
        "benchmark": benchmark,
        "system": system_name or settings.eval.system,
        "limit": limit,
        "selection": None if selection is None else dict(selection),
        "answer_config_hash": settings.answer_config_hash(),
        "git_sha": git_sha(),
        "questions_hash": None if questions is None else questions_hash(questions),
    }


def _differences(manifest: Mapping[str, Any], identity: Mapping[str, Any]) -> list[str]:
    """What differs, named for the user."""
    result = []
    for key in ("benchmark", "system"):
        if manifest.get(key) != identity[key]:
            there = clean(str(manifest.get(key)))
            result.append(f"{key} ({there!r} there, {identity[key]!r} now)")
    if any(manifest.get(key) != identity[key] for key in ("selection", "limit")):
        result.append("selection (--group, --sample, --seed, --split or --limit)")
    if manifest.get("answer_config_hash") != identity["answer_config_hash"]:
        result.append("answer_config_hash (settings other than the judge's)")
    if manifest.get("git_sha") != identity["git_sha"]:
        there = clean(str(manifest.get("git_sha")))[:12]
        result.append(f"git commit ({there} there, {identity['git_sha'][:12]} now)")
    # A run over a stream of unknown length has none; its lines are still checked one by one.
    if manifest.get("questions_hash") not in (None, identity["questions_hash"]):
        result.append("questions_hash (the questions of the dataset)")
    return result


def run_benchmark(
    benchmark: str,
    items: Iterable[BenchItem],
    system: MemorySystem,
    judge: Judge | None,
    settings: Settings,
    out: Path,
    *,
    limit: int | None = None,
    system_name: str | None = None,
    selection: Mapping[str, Any] | None = None,
    held_out: bool | None = None,
    questions: Sequence[Question] | None = None,
    resume: bool = False,
    overwrite: bool = False,
) -> RunResult:
    """Run ``items`` (at most ``limit``) through ``system`` and write the results into ``out``.

    Consecutive items with one ``group`` share one reset and ingest; an item without a group gets
    its own. Items of one group with different inputs raise ``EvalError``. ``selection`` and
    ``held_out`` say how ``items`` were chosen (``agentmem.eval.selection``) and are recorded in
    the manifest.

    ``questions`` identifies ``items`` (``agentmem.eval.selection.identify``); it is worked out
    here if ``items`` is a sequence or the run resumes. A directory that holds a run raises
    ``RunRefused`` unless ``resume`` or ``overwrite`` is set. Without a ``judge`` the answers
    get no verdict; so do those of a resumed run whose verdicts are from another judge, as one
    run never holds two judges' verdicts.

    A remote judge needs ``eval.judge_token_limit`` (``JudgingError``, before anything is
    written). If judging stops, ``judging_stopped`` of the result says why.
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

    if questions is None and (resume or isinstance(items, Sequence)):
        capped = list(capped)
        questions = identify(capped)
    earlier = check_output(
        out,
        benchmark,
        settings,
        questions=questions,
        limit=limit,
        system_name=system_name,
        selection=selection,
        resume=resume,
        overwrite=overwrite,
    )
    if judge is not None and earlier is not None and earlier.judged_by_another(settings):
        logger.warning("the run has verdicts from another judge; new answers are not judged")
        judge = None
    judging = None if judge is None else _Judging(judge, judge_budget(settings), str(out))

    run = RunDir(out)
    manifest: dict[str, Any] = {
        **manifest_dict(settings, {} if judge is None else {"judge": judge.model_id}),
        "judge": None if judge is None else judge_identity(settings),
        **_identity(benchmark, settings, system_name, selection, limit, questions),
        "held_out": held_out,
        "status": "running",
        "started_at": started.isoformat(),
        "seconds": None,
        "git_dirty": git_dirty(),
        "model_endpoints": model_endpoints(settings),
    }
    # The time spent before; unknown if the run was killed before it could write it.
    spent: float | None = 0.0
    if earlier is None:
        run.start(manifest)
    else:
        spent = earlier.manifest.get("seconds")
        manifest["started_at"] = earlier.manifest.get("started_at", manifest["started_at"])
        dirty = (earlier.manifest.get("git_dirty"), manifest["git_dirty"])
        manifest["git_dirty"] = True if True in dirty else None if None in dirty else False
        if judge is None and _has_verdicts(earlier.lines):
            _keep_judge(manifest, earlier.manifest)
        run.resume(manifest)

    def seconds() -> float | None:
        return None if spent is None else spent + time.perf_counter() - started_clock

    try:
        kept = {} if earlier is None else earlier.lines
        _run_items(run, benchmark, capped, system, judging, kept)
        run.order_results()
        manifest.update(
            status="complete",
            seconds=seconds(),
            vram_mib=metrics.probe_vram(),
        )
        stopped = None if judging is None else judging.stopped
        if stopped is not None:
            mark_judging_stopped(manifest)
        run.write_manifest(manifest)
    except BaseException:
        manifest.update(status="incomplete", seconds=seconds())
        try:
            run.write_manifest(manifest)
        except OSError:
            # The error that stopped the run is the one to report.
            logger.warning("could not mark the run as incomplete", exc_info=True)
        raise
    summary = summarize(run)
    run.write_summary(summary)
    return RunResult(out, summary, stopped)


def _keep_judge(manifest: dict[str, Any], earlier: Mapping[str, Any]) -> None:
    """A resumed run without a judge still names the judge of the verdicts it keeps."""
    manifest["judge"] = earlier.get("judge")
    ids = earlier.get("model_ids") or {}
    kept = {key: ids[key] for key in ("judge", "judge_host", "task:judge") if key in ids}
    manifest["model_ids"] = {**manifest["model_ids"], **kept}


def _run_items(
    run: RunDir,
    benchmark: str,
    items: Iterable[BenchItem],
    system: MemorySystem,
    judging: _Judging | None,
    kept: Mapping[int, Mapping[str, Any]],
) -> None:
    """Answer ``items`` in order, writing each line and each ingest into ``run`` as it happens.

    ``kept`` holds the lines of the run that is resumed: an answered question is not asked
    again, and a group is ingested only if one of its questions is asked.
    """
    digests: dict[str, str] = {}
    previous: BenchItem | None = None
    hasher = ItemHasher()
    prepared = False
    failure: Exception | None = None
    for index, item in enumerate(items):
        if previous is None or item.group is None or item.group != previous.group:
            prepared = False
        previous = item
        digest, item_hash = hasher(item)
        if item.group is not None and digests.setdefault(item.group, digest) != digest:
            raise EvalError(f"items of group {clean(item.group)!r} have different inputs")
        earlier = kept.get(index)
        if earlier is not None:
            if (earlier["item_id"], earlier["item_hash"]) != (item.item_id, item_hash):
                raise _mismatch(run.path, item.item_id)
            if earlier["error"] is None:
                continue
        if not prepared:
            failure = _prepare(run, system, item)
            prepared = True
        identity = {
            "item_id": item.item_id,
            "index": index,
            "item_hash": item_hash,
            "group": item.group,
            "cluster": item.group or (benchmark if benchmark == "drift" else item.item_id),
            "category": item.category,
            "attempts": 1 if earlier is None else earlier.get("attempts", 1) + 1,
        }
        line = _run_item(item, identity, system, judging, failure)
        if earlier is None:
            run.append_result(line)
        else:
            run.replace_result(line)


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
    judging: _Judging | None,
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
        "judge_model": None,
        "judge_usage": None,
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
        line["token_f1"] = metrics.token_f1(prediction, item.gold_answer)
        line["exact_match"] = metrics.exact_match(prediction, item.gold_answer)
        line["latency_seconds"] = latency
        _explain(system, item, line)
    except Exception as error:
        logger.debug("item %s failed", item.item_id, exc_info=True)
        line.update(
            prediction=None,
            token_f1=None,
            exact_match=None,
            latency_seconds=None,
            error=_describe(error),
        )
    else:
        if judging is not None:
            judging.grade(line)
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
    "Resumption",
    "RunRefused",
    "RunResult",
    "check_output",
    "create_judge",
    "create_system",
    "default_out",
    "load_items",
    "run_benchmark",
]
