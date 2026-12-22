"""Judging answers, as part of a run or later (architecture §13.4, ADR-0016 §2-3).

``judge_lines`` grades result lines; ``agentmem eval`` calls it for each answer as it is given,
and ``judge_runs`` (``agentmem eval-judge``) for the saved answers that have no verdict. A judge
failure is recorded as ``judge_error`` and leaves the rest of the line as it is.

A manifest names the judge of its verdicts in ``judge`` (``judge_identity``, or ``None``), so
that one run never holds verdicts of two judges.

A judge on another machine costs money, so it needs ``eval.judge_token_limit`` (ADR-0017 §4).
``Budget`` adds its tokens up in a ledger across runs. At the limit, or when the server reports a
used-up quota, ``JudgingStopped`` is raised: the answers stay saved, and the run is
``incomplete``.
"""

import hashlib
import json
import logging
import math
import random
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import httpx

from agentmem.config import Settings, model_endpoints
from agentmem.eval.datasets.errors import clean
from agentmem.eval.judge import PROMPT_SHA256, judge_prompt
from agentmem.eval.runs import RunDir, append_line, read_whole_lines
from agentmem.eval.summary import summarize
from agentmem.eval.types import Verdict
from agentmem.llm.base import LLMQuotaError
from agentmem.llm.usage import Usage
from agentmem.netutil import is_loopback_host

logger = logging.getLogger(__name__)

_MAX_ERROR = 300
LEDGER = Path("eval") / "runs" / "judge-ledger.jsonl"
"""Relative to the working directory, like the default run directories."""
_STOPPED = "status_before_judging_stopped"


class Judge(Protocol):
    """A judge may also offer ``usage() -> Usage | None``, found with ``getattr``."""

    @property
    def model_id(self) -> str: ...

    def judge(self, question: str, gold_answer: str, prediction: str) -> Verdict: ...


class JudgingError(Exception):
    """A run is missing, unreadable or cannot be written, or judging may not start."""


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


class JudgingStopped(JudgingError):
    """No further judge call may be made; what is answered and graded so far is saved."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.tally = Tally()
        self.nothing_changed = False
        """Whether it stopped before any run was touched."""


class Budget:
    """The token limit of a remote judge and the ledger that counts against it."""

    def __init__(self, limit: int, max_tokens: int, ledger: Path = LEDGER) -> None:
        self.limit = limit
        self.ledger = ledger
        self._max_tokens = max_tokens

    def total(self) -> int:
        """The tokens in the ledger. A ledger that cannot be read is never taken as empty."""
        total = 0
        try:
            # A dangling link does not "exist" but must still be refused.
            if not self.ledger.exists() and not self.ledger.is_symlink():
                return 0
            for text in read_whole_lines(self.ledger):
                tokens = json.loads(text)["tokens"]
                if type(tokens) is not int or tokens < 0:
                    raise ValueError("tokens")
                total += tokens
        except (OSError, ValueError, KeyError, TypeError, RecursionError) as error:
            raise self._unusable("read", error) from None
        return total

    def check(self) -> None:
        """Raise ``JudgingStopped`` unless another call may be made."""
        total = self.total()
        if total >= self.limit:
            raise JudgingStopped(
                f"the judge token limit is reached: {total} of eval.judge_token_limit "
                f"{self.limit} tokens are used (ledger {self.ledger}); raise the limit to go on"
            )

    def prepare(self) -> None:
        """Check, before any call, that the ledger can be read and written."""
        self.total()
        try:
            self.ledger.parent.mkdir(parents=True, exist_ok=True)
            append_line(self.ledger, None)
        except OSError as error:
            raise self._unusable("write", error) from None

    def record(self, run: str, line: dict[str, Any], model: str, used: Usage | None) -> None:
        """Enter the call that graded ``line``: no question, answer or key."""
        record = {
            "time": datetime.now(UTC).isoformat(),
            "run": run,
            "item": line.get("item_id"),
            "model": model,
            "tokens": self._charge(line, used),
        }
        try:
            append_line(self.ledger, record)
        except OSError as error:
            raise self._unusable("write", error) from None

    def _charge(self, line: dict[str, Any], used: Usage | None) -> int:
        """The reported tokens; without them, prompt characters / 3 + ``max_tokens``."""
        reported = 0 if used is None else used.prompt_tokens + used.completion_tokens
        unreported = 1
        if used is not None:
            unreported = used.calls_without_usage or int(reported == 0)
        prompt = judge_prompt(line["question"], line["gold_answer"], line["prediction"])
        return reported + unreported * (math.ceil(len(prompt) / 3) + self._max_tokens)

    def _unusable(self, action: str, error: Exception) -> JudgingStopped:
        # Never the message of a parse error: it can quote the file.
        reason = error.strerror if isinstance(error, OSError) else None
        return JudgingStopped(
            f"cannot {action} the judge ledger {self.ledger}: "
            f"{reason or type(error).__name__}; repair it to go on"
        )


def judge_budget(settings: Settings) -> Budget | None:
    """The budget of the configured judge; ``None`` for a judge on this machine.

    Raises ``JudgingError``, before any call, if a remote judge has no limit or its ledger cannot
    be used.
    """
    model = settings.models.judge
    if is_loopback_host(httpx.URL(model.base_url).host):
        return None
    if settings.eval.judge_token_limit is None:
        raise JudgingError(
            "the judge is not on this machine, so eval.judge_token_limit must be set "
            "(the total tokens it may use)"
        )
    budget = Budget(settings.eval.judge_token_limit, model.max_tokens)
    try:
        budget.prepare()
    except JudgingStopped as error:
        raise JudgingError(str(error)) from None
    return budget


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
    *,
    budget: Budget | None = None,
    run: str = "",
) -> Tally:
    """Grade the answered ``lines`` in place; ``save`` is called after each one.

    Each line gets ``verdict``, ``judge_error``, ``judge_model`` (the model the server says it
    used, else the one asked for) and ``judge_usage``.

    With a ``budget``, it is checked before every call and each call is entered in its ledger
    under ``run``. ``JudgingStopped`` carries the tally up to then.
    """
    answers = errors = 0
    total: Usage | None = None
    try:
        for line in lines:
            if budget is not None:
                budget.check()
            before = _usage_of(judge)
            verdict: str | None = None
            failure: str | None = None
            quota: str | None = None
            unrecorded: JudgingStopped | None = None
            used: Usage | None = None
            model = judge.model_id
            try:
                verdict = str(
                    judge.judge(line["question"], line["gold_answer"], line["prediction"])
                )
            except LLMQuotaError as error:
                quota = str(error)
            except Exception as error:
                logger.debug("judging item %s failed", line.get("item_id"), exc_info=True)
                # The class name and a bounded message: model errors are already free of secrets.
                failure = clean(f"{type(error).__name__}: {error}", _MAX_ERROR)
            finally:
                # Also after an interruption: the call may have been paid for.
                after = _usage_of(judge)
                used = None if before is None or after is None else after - before
                if used is not None and len(used.models) == 1:
                    model = used.models[0]
                # No request, no charge (an empty answer is graded without one).
                if budget is not None and (used is None or used.calls):
                    try:
                        budget.record(run, line, model, used)
                    except JudgingStopped as error:
                        unrecorded = error
            if quota is not None:
                raise JudgingStopped(f"{quota}; raise the quota to go on")
            counts: dict[str, int] | None = None
            if used is not None:
                counts = asdict(used)
                del counts["model_replies"]
                total = used if total is None else total + used
            line.update(verdict=verdict, judge_error=failure, judge_model=model, judge_usage=counts)
            answers += 1
            errors += failure is not None
            if save is not None:
                save(line)
            if unrecorded is not None:
                raise unrecorded
    except JudgingStopped as stop:
        stop.tally = Tally(answers, errors, total)
        raise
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

    A remote judge is held to its token limit (``judge_budget``). When judging stops, the runs
    with answers still to grade are marked ``incomplete`` and ``JudgingStopped`` is raised.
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
    budget = judge_budget(settings)
    judge = create_judge()
    if rejudge:
        answered = any(line["error"] is None for loaded in runs for line in loaded.lines)
        if budget is not None and answered:
            try:
                budget.check()  # old verdicts are not dropped if none can be given instead
            except JudgingStopped as stop:
                stop.nothing_changed = True
                raise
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
    stopped: JudgingStopped | None = None
    for position, loaded in enumerate(runs):
        targets = [line for owner, line in pool if owner == position]
        tally = Tally()
        try:
            try:
                if targets and stopped is None:
                    _name_judge(loaded, identity, judge.model_id)
                    try:
                        tally = judge_lines(
                            judge,
                            targets,
                            loaded.run.replace_result,
                            budget=budget,
                            run=str(loaded.name),
                        )
                    except JudgingStopped as stop:
                        stopped, tally = stop, stop.tally
            finally:
                # Also after an interruption: the summary must match the lines saved so far.
                loaded.run.write_summary(summarize(loaded.run))
            if tally.answers < len(targets):
                mark_judging_stopped(loaded.manifest)
                loaded.run.write_manifest(loaded.manifest)
            else:
                _restore_status(loaded)
        except OSError as error:
            raise _failure("write", loaded.name, error) from error
        answers += tally.answers
        errors += tally.errors
        if tally.usage is not None:
            total = tally.usage if total is None else total + tally.usage
    if stopped is not None:
        stopped.tally = Tally(answers, errors, total)
        raise stopped
    return Tally(answers, errors, total)


def mark_judging_stopped(manifest: dict[str, Any]) -> None:
    """Set the run of ``manifest`` to ``incomplete``, remembering what it was."""
    manifest.setdefault(_STOPPED, manifest.get("status"))
    manifest["status"] = "incomplete"


def _restore_status(loaded: _Loaded) -> None:
    """Undo ``mark_judging_stopped`` once every answer of the run has been judged."""
    if _STOPPED not in loaded.manifest:
        return
    if any(
        line["error"] is None and line["verdict"] is None and line.get("judge_error") is None
        for line in loaded.lines
    ):
        return
    loaded.manifest["status"] = loaded.manifest.pop(_STOPPED)
    loaded.run.write_manifest(loaded.manifest)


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
