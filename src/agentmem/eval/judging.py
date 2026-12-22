"""Judging answers, as part of a run or later (architecture §13.4, ADR-0016 §2-3).

``judge_lines`` grades result lines; ``agentmem eval`` calls it for each answer as it is given,
and ``judge_runs`` (``agentmem eval-judge``) for the saved answers that have no verdict. A judge
failure is recorded as ``judge_error`` and leaves the rest of the line as it is.

A manifest names the judge of its verdicts in ``judge`` (``judge_identity``, or ``None``), so
that one run never holds verdicts of two judges.
"""

import hashlib
import json
import logging
import random
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from agentmem.config import Settings, model_endpoints
from agentmem.eval.datasets.errors import clean
from agentmem.eval.judge import PROMPT_SHA256
from agentmem.eval.runs import RunDir
from agentmem.eval.summary import summarize
from agentmem.eval.types import Verdict
from agentmem.llm.usage import Usage

logger = logging.getLogger(__name__)

_MAX_ERROR = 300


class Judge(Protocol):
    """A judge may also offer ``usage() -> Usage | None``, found with ``getattr``."""

    @property
    def model_id(self) -> str: ...

    def judge(self, question: str, gold_answer: str, prediction: str) -> Verdict: ...


class JudgingError(Exception):
    """A run is missing, unreadable or cannot be written."""


class JudgingRefused(JudgingError):
    """The request cannot be met as given: a usage error."""


@dataclass(frozen=True)
class Tally:
    """What one call of ``judge_lines`` or ``judge_runs`` did."""

    answers: int = 0
    """Answers the judge was asked to grade."""
    errors: int = 0
    usage: Usage | None = None
    """``None`` if the judge cannot tell what it used."""

    @property
    def graded(self) -> int:
        return self.answers - self.errors


def judge_identity(settings: Settings) -> dict[str, Any]:
    """What makes verdicts comparable: the manifest's ``judge``, without keys or extra values."""
    model = settings.models.judge
    extra_body = json.dumps(model.extra_body, sort_keys=True)
    return {
        "host": model_endpoints(settings)["judge"]["host"],
        "model": model.model,
        "request": {
            "max_tokens": model.max_tokens,
            "max_tokens_field": model.max_tokens_field,
            "temperature": model.temperature,
            "send_temperature": model.send_temperature,
            "structured_output": model.structured_output,
        },
        "extra_body_sha256": hashlib.sha256(extra_body.encode()).hexdigest(),
        "prompt_sha256": PROMPT_SHA256,
    }


def _usage_of(judge: Judge) -> Usage | None:
    usage = getattr(judge, "usage", None)
    return usage() if callable(usage) else None


def judge_lines(
    judge: Judge,
    lines: Iterable[dict[str, Any]],
    save: Callable[[dict[str, Any]], None] | None = None,
) -> Tally:
    """Grade the answered ``lines`` in place; ``save`` is called after each one.

    Each line gets ``verdict``, ``judge_error``, ``judge_model`` (the model the server says it
    used, else the one asked for) and ``judge_usage``.
    """
    answers = errors = 0
    total: Usage | None = None
    for line in lines:
        before = _usage_of(judge)
        verdict: str | None = None
        failure: str | None = None
        try:
            verdict = str(judge.judge(line["question"], line["gold_answer"], line["prediction"]))
        except Exception as error:
            logger.debug("judging item %s failed", line.get("item_id"), exc_info=True)
            # The class name and a bounded message: model errors are already free of secrets.
            failure = clean(f"{type(error).__name__}: {error}", _MAX_ERROR)
        after = _usage_of(judge)
        used = None if before is None or after is None else after - before
        model = judge.model_id
        counts: dict[str, int] | None = None
        if used is not None:
            if len(used.models) == 1:
                model = used.models[0]
            counts = asdict(used)
            del counts["model_replies"]
            total = used if total is None else total + used
        line.update(verdict=verdict, judge_error=failure, judge_model=model, judge_usage=counts)
        answers += 1
        errors += failure is not None
        if save is not None:
            save(line)
    return Tally(answers, errors, total)


@dataclass
class _Loaded:
    name: Path
    run: RunDir
    manifest: dict[str, Any]
    lines: list[dict[str, Any]]


def _failure(action: str, path: Path, error: Exception) -> JudgingError:
    # Never the message of a parse error: it can quote the file.
    reason = error.strerror if isinstance(error, OSError) else None
    return JudgingError(f"cannot {action} run {clean(path)}: {reason or type(error).__name__}")


def _load(path: Path) -> _Loaded:
    run = RunDir(path)
    try:
        manifest = run.read_manifest()
        summarize(run)  # reads every file, so that a damaged run is refused before any call
        run.check_links(manifest["benchmark"])
        lines = run.read_results()
        indexes = set()
        for line in lines:
            index = line["index"]
            if not isinstance(index, int) or index in indexes:
                raise ValueError("index")
            indexes.add(index)
            if line["error"] is None:
                for key in ("question", "gold_answer", "prediction"):
                    if not isinstance(line[key], str):
                        raise TypeError(key)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as error:
        raise _failure("read", path, error) from error
    return _Loaded(path, run, manifest, lines)


def judge_runs(
    paths: Sequence[Path],
    settings: Settings,
    create_judge: Callable[[], Judge],
    *,
    sample: int | None = None,
    seed: int = 0,
    rejudge: bool = False,
) -> Tally:
    """Grade the answers without a verdict in the runs in ``paths`` and rebuild their summaries.

    ``sample`` is the number of answers to draw, by ``seed``, from all the runs together.
    ``rejudge`` drops every old verdict first. Everything is checked, and the judge is created,
    before anything is changed. The caller closes what ``create_judge`` returns.
    """
    if len({path.resolve() for path in paths}) != len(paths):
        raise JudgingRefused("a run is named more than once")
    runs = [_load(path) for path in paths]
    identity = judge_identity(settings)
    if not rejudge:
        for loaded in runs:
            judged = any(line["verdict"] is not None for line in loaded.lines)
            if judged and loaded.manifest.get("judge") != identity:
                raise JudgingRefused(
                    f"run {clean(loaded.name)} has verdicts from another judge; pass --rejudge "
                    "to drop them and grade again"
                )
    judge = create_judge()
    if rejudge:
        for loaded in runs:
            _drop_verdicts(loaded)

    pool = [
        (position, line)
        for position, loaded in enumerate(runs)
        for line in sorted(loaded.lines, key=lambda line: line["index"])
        if line["error"] is None and line["verdict"] is None
    ]
    if sample is not None and sample < len(pool):
        rng = random.Random(seed)  # noqa: S311 - a reproducible sample, not a secret
        pool = [pool[i] for i in sorted(rng.sample(range(len(pool)), sample))]

    answers = errors = 0
    total: Usage | None = None
    for position, loaded in enumerate(runs):
        targets = [line for owner, line in pool if owner == position]
        try:
            if targets:
                _name_judge(loaded, identity, judge.model_id)
            try:
                tally = judge_lines(judge, targets, loaded.run.replace_result)
            finally:
                # Also after an interruption: the summary must match the lines saved so far.
                loaded.run.write_summary(summarize(loaded.run))
        except OSError as error:
            raise _failure("write", loaded.name, error) from error
        answers += tally.answers
        errors += tally.errors
        if tally.usage is not None:
            total = tally.usage if total is None else total + tally.usage
    return Tally(answers, errors, total)


def _drop_verdicts(loaded: _Loaded) -> None:
    for line in loaded.lines:
        line.update(verdict=None, judge_error=None, judge_model=None, judge_usage=None)
    try:
        # The lines first: old verdicts must never stand beside a new judge's name.
        loaded.run.write_results(loaded.lines)
        loaded.manifest["judge"] = None
        loaded.run.write_manifest(loaded.manifest)
    except OSError as error:
        raise _failure("write", loaded.name, error) from error


def _name_judge(loaded: _Loaded, identity: dict[str, Any], model_id: str) -> None:
    """Record the judge in the manifest before its first verdict is saved."""
    loaded.manifest["judge"] = identity
    ids = dict(loaded.manifest.get("model_ids") or {})
    ids.update({"judge": identity["model"], "judge_host": identity["host"], "task:judge": model_id})
    loaded.manifest["model_ids"] = ids
    loaded.run.write_manifest(loaded.manifest)
