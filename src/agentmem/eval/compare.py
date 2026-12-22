"""Compare finished runs question by question (architecture §13.5, ADR-0018).

``compare`` reads run directories through ``RunDir`` and writes nothing; ``render_markdown``
turns its result into the report of ``agentmem eval-compare``. Every difference is run minus base
over the questions both runs have a number for, with a cluster-robust Student t interval.
"""

import functools
import math
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

from agentmem.eval import metrics
from agentmem.eval.datasets.errors import clean
from agentmem.eval.runs import RunDir
from agentmem.eval.types import Verdict

_CONFIDENCE = 0.95
_MAX_LISTED = 20
_USAGE_COUNTS = ("calls", "prompt_tokens", "completion_tokens", "calls_without_usage")
_NOT_ANSWER_MODELS = ("embedding", "judge", "judge_host")


class CompareError(Exception):
    """A run directory is missing, unreadable or not in the expected form."""


class RefusedError(CompareError):
    """The runs were read but must not be compared."""


@dataclass(frozen=True)
class Estimate:
    """A mean paired difference; ``low`` and ``high`` are ``None`` without an interval."""

    n: int
    clusters: int
    difference: float | None
    low: float | None
    high: float | None


@dataclass(frozen=True)
class Row:
    """One slice of the paired questions: all, a query type, a category or the updates."""

    label: str
    base: float | None
    run: float | None
    estimate: Estimate
    wins: int | None = None
    """Questions only the run got right; ``None`` for scores that are not right or wrong."""
    losses: int | None = None


@dataclass(frozen=True)
class Costs:
    """``None`` where the run recorded nothing to compute a number from."""

    ingest_seconds: float
    latency_p50_seconds: float | None
    latency_p95_seconds: float | None
    ingest_calls_per_question: float | None
    ingest_tokens_per_question: float | None
    answer_calls_per_question: float | None
    answer_tokens_per_question: float | None
    calls_without_usage: int
    """Calls whose tokens are not in the token figures."""


@dataclass(frozen=True)
class RunReport:
    path: str
    system: str
    errors: tuple[str, ...]
    """Ids of the questions the system gave no answer to."""
    judge_errors: tuple[str, ...]
    unreadable: tuple[str, ...]
    unjudged: tuple[str, ...]
    """Answered questions that nobody has tried to judge."""
    costs: Costs


@dataclass(frozen=True)
class Against:
    """One run against the base."""

    run: RunReport
    warnings: tuple[str, ...]
    accuracy: tuple[Row, ...]
    errors_as_wrong: tuple[Row, ...]
    token_f1: tuple[Row, ...]


@dataclass(frozen=True)
class Comparison:
    benchmark: str
    questions: int
    base: RunReport
    runs: tuple[Against, ...]


# --- Statistics ---------------------------------------------------------------


def _central_probability(t: float, df: int) -> float:
    """``P(|T| < t)`` for Student's t with a whole ``df`` (Abramowitz & Stegun 26.7.3-4)."""
    theta = math.atan(t / math.sqrt(df))
    cos2 = math.cos(theta) ** 2
    odd = df % 2
    term = math.cos(theta) if odd else 1.0
    total = 0.0
    for k in range(df // 2):
        total += term
        step = 2 * k + 1 + odd
        term *= cos2 * step / (step + 1)
    total *= math.sin(theta)
    return 2 / math.pi * (theta + total) if odd else total


@functools.cache
def t_quantile(df: int) -> float:
    """``t(0.975, df)``, the half-width factor of a two-sided 95% interval."""
    if df < 1:
        raise ValueError("df must be at least 1")
    low, high = 0.0, 1000.0
    for _ in range(60):
        middle = (low + high) / 2
        if _central_probability(middle, df) < _CONFIDENCE:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def paired_estimate(differences: Sequence[tuple[str, float]]) -> Estimate:
    """The mean of ``(cluster, difference)`` pairs and its cluster-robust interval.

    ``var = G/(G-1) * sum((s_g - d*n_g)^2) / N^2`` and ``d +/- t(0.975, G-1)*sqrt(var)``.
    """
    n = len(differences)
    clusters: dict[str, list[float]] = {}
    for cluster, difference in differences:
        clusters.setdefault(cluster, []).append(difference)
    g = len(clusters)
    if not n:
        return Estimate(0, 0, None, None, None)
    mean = math.fsum(d for _, d in differences) / n
    if g < 2:
        return Estimate(n, g, mean, None, None)
    squares = math.fsum((math.fsum(v) - mean * len(v)) ** 2 for v in clusters.values())
    half = t_quantile(g - 1) * math.sqrt(g / (g - 1) * squares / n**2)
    return Estimate(n, g, mean, mean - half, mean + half)


# --- Reading a run ------------------------------------------------------------


@dataclass(frozen=True)
class _Line:
    item_id: str
    item_hash: str
    cluster: str
    query_type: str
    category: str | None
    tests_update: bool
    verdict: str | None
    failed: bool
    """The system gave no answer (a judge failure is not the system's)."""
    judge_failed: bool
    token_f1: float | None
    latency: float | None
    usage: dict[str, int] | None


@dataclass(frozen=True)
class _Run:
    path: str
    manifest: dict[str, Any]
    lines: dict[str, _Line]
    ingest_seconds: float
    ingest_usage: list[dict[str, int] | None]


_T = TypeVar("_T")


def _expect(value: object, kind: type[_T]) -> _T:
    if not isinstance(value, kind):
        raise TypeError(f"expected {kind.__name__}")
    return value


def _optional_text(value: object) -> str | None:
    return None if value is None else _expect(value, str)


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError("expected a number")
    if not (math.isfinite(value) and value >= 0):
        raise ValueError("expected a finite number that is not negative")
    return float(value)


def _usage(value: object) -> dict[str, int] | None:
    """The counts of all tasks of one record added up; ``None`` if it has no usage."""
    if value is None:
        return None
    total = dict.fromkeys(_USAGE_COUNTS, 0)
    for counts in _expect(value, dict).values():
        for name in _USAGE_COUNTS:
            total[name] += _expect(_expect(counts, dict).get(name, 0), int)
    return total


def _line(record: object) -> _Line:
    line = _expect(record, dict)
    verdict = _optional_text(line["verdict"])
    if verdict is not None:
        verdict = Verdict(verdict).value
    judge_failed = line.get("judge_error") is not None
    return _Line(
        item_id=_expect(line["item_id"], str),
        item_hash=_expect(line["item_hash"], str),
        cluster=_expect(line["cluster"], str),
        query_type=_expect(line["query_type"], str),
        category=_optional_text(line.get("category")),
        tests_update=_expect(line["tests_update"], bool),
        verdict=verdict,
        failed=line["error"] is not None and not judge_failed,
        judge_failed=judge_failed,
        token_f1=None if line["token_f1"] is None else _number(line["token_f1"]),
        latency=None if line["latency_seconds"] is None else _number(line["latency_seconds"]),
        usage=_usage(line.get("usage")),
    )


def _read(run: RunDir) -> _Run:
    try:
        manifest = run.read_manifest()
        _expect(manifest["benchmark"], str)
        _expect(manifest["system"], str)
        _expect(manifest.get("model_ids", {}), dict)
        lines: dict[str, _Line] = {}
        for record in run.read_results():
            line = _line(record)
            if line.item_id in lines:
                raise ValueError("repeated item id")
            lines[line.item_id] = line
        ingests = [_expect(record, dict) for record in run.read_ingests()]
        return _Run(
            path=str(run.path),
            manifest=manifest,
            lines=lines,
            ingest_seconds=math.fsum(_number(record["seconds"]) for record in ingests),
            ingest_usage=[_usage(record.get("usage")) for record in ingests],
        )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        OverflowError,
        RecursionError,
    ) as error:
        # Never the message of a parse error: it can quote the file.
        reason = error.strerror if isinstance(error, OSError) else None
        if isinstance(error, KeyError):
            reason = f"missing key {clean(error)}"
        raise CompareError(
            f"cannot read run {clean(run.path)}: {reason or type(error).__name__}"
        ) from error


# --- Refusals and warnings ----------------------------------------------------


def _judge(manifest: dict[str, Any]) -> Any:
    """The judge of a run, an opaque value that is only compared for equality."""
    if "judge" in manifest:
        return manifest["judge"]
    # A manifest without the key names its judge only among the model ids.
    ids = manifest.get("model_ids", {})
    return (ids.get("judge"), ids.get("judge_host"))


def _check_finished(run: _Run) -> None:
    if run.manifest.get("status") != "complete":
        raise RefusedError(f"run {clean(run.path)} has unfinished questions (not complete)")


def _check_comparable(base: _Run, run: _Run) -> None:
    def refuse(reason: str) -> RefusedError:
        return RefusedError(f"cannot compare {clean(run.path)} with {clean(base.path)}: {reason}")

    if run.manifest["benchmark"] != base.manifest["benchmark"]:
        raise refuse("the benchmarks differ")
    if run.lines.keys() != base.lines.keys():
        raise refuse(
            f"the question sets differ ({len(base.lines.keys() - run.lines.keys())} only in the "
            f"base, {len(run.lines.keys() - base.lines.keys())} only in the run)"
        )
    changed = sorted(
        i for i, line in run.lines.items() if line.item_hash != base.lines[i].item_hash
    )
    if changed:
        raise refuse(
            f"the question contents (item_hash) differ for {len(changed)} question(s), "
            f"first {clean(changed[0], 80)}"
        )
    if _judge(run.manifest) != _judge(base.manifest):
        raise refuse("the judge differs")


def _warnings(base: _Run, run: _Run) -> tuple[str, ...]:
    def models(manifest: dict[str, Any]) -> dict[str, Any]:
        ids = manifest.get("model_ids", {})
        return {
            name: model
            for name, model in ids.items()
            if name not in _NOT_ANSWER_MODELS and not name.endswith("_host")
        }

    found = []
    if models(run.manifest) != models(base.manifest):
        found.append("the answer models differ")
    if run.manifest.get("model_ids", {}).get("embedding") != base.manifest.get("model_ids", {}).get(
        "embedding"
    ):
        found.append("the embedders differ")
    shas = [manifest.get("git_sha") for manifest in (base.manifest, run.manifest)]
    if shas[0] != shas[1]:
        found.append("the code versions (git commit) differ")
    elif shas[0] in (None, "unknown"):
        found.append("the code version is unknown")
    if base.manifest.get("git_dirty") or run.manifest.get("git_dirty"):
        found.append("the code versions may differ: a run had uncommitted changes")
    return tuple(found)


# --- Comparing ----------------------------------------------------------------


def _slices(lines: Sequence[_Line]) -> list[tuple[str, list[str]]]:
    """Each table row's label and question ids."""
    result = [("overall", [line.item_id for line in lines])]
    keys: tuple[tuple[str, Callable[[_Line], str | None]], ...] = (
        ("query type", lambda line: line.query_type),
        ("category", lambda line: line.category),
    )
    for name, value_of in keys:
        groups: dict[str, list[str]] = {}
        for line in lines:
            value = value_of(line)
            if value is not None:
                groups.setdefault(value, []).append(line.item_id)
        result.extend((f"{name}: {value}", ids) for value, ids in sorted(groups.items()))
    result.append(("tests_update", [line.item_id for line in lines if line.tests_update]))
    return result


def _correct(line: _Line) -> float | None:
    if line.failed or line.judge_failed:
        return None
    if line.verdict == Verdict.CORRECT:
        return 1.0
    return 0.0 if line.verdict == Verdict.INCORRECT else None


def _correct_or_failed(line: _Line) -> float | None:
    return 0.0 if line.failed else _correct(line)


def _rows(
    base: _Run, run: _Run, score: Callable[[_Line], float | None], *, binary: bool
) -> tuple[Row, ...]:
    rows = []
    for label, ids in _slices(list(base.lines.values())):
        pairs = []
        for item_id in ids:
            before, after = score(base.lines[item_id]), score(run.lines[item_id])
            if before is not None and after is not None:
                # The base's cluster, so both sides of a pair are in the same one.
                pairs.append((base.lines[item_id].cluster, before, after))
        rows.append(
            Row(
                label=label,
                base=math.fsum(p[1] for p in pairs) / len(pairs) if pairs else None,
                run=math.fsum(p[2] for p in pairs) / len(pairs) if pairs else None,
                estimate=paired_estimate([(c, after - before) for c, before, after in pairs]),
                wins=sum(after > before for _, before, after in pairs) if binary else None,
                losses=sum(after < before for _, before, after in pairs) if binary else None,
            )
        )
    return tuple(rows)


def _per_question(
    records: Sequence[dict[str, int] | None], names: Sequence[str], questions: int
) -> float | None:
    used = [record for record in records if record is not None]
    if not used or not questions:
        return None
    return sum(record[name] for record in used for name in names) / questions


def _report(run: _Run) -> RunReport:
    lines = list(run.lines.values())
    latencies = [line.latency for line in lines if not line.failed and line.latency is not None]
    answer_usage = [line.usage for line in lines]
    tokens = ("prompt_tokens", "completion_tokens")
    return RunReport(
        path=run.path,
        system=run.manifest["system"],
        errors=tuple(line.item_id for line in lines if line.failed),
        judge_errors=tuple(line.item_id for line in lines if line.judge_failed),
        unreadable=tuple(line.item_id for line in lines if line.verdict == Verdict.UNPARSEABLE),
        unjudged=tuple(
            line.item_id
            for line in lines
            if line.verdict is None and not line.failed and not line.judge_failed
        ),
        costs=Costs(
            ingest_seconds=run.ingest_seconds,
            latency_p50_seconds=statistics.median(latencies) if latencies else None,
            latency_p95_seconds=metrics.p95_latency(latencies),
            ingest_calls_per_question=_per_question(run.ingest_usage, ("calls",), len(lines)),
            ingest_tokens_per_question=_per_question(run.ingest_usage, tokens, len(lines)),
            answer_calls_per_question=_per_question(answer_usage, ("calls",), len(lines)),
            answer_tokens_per_question=_per_question(answer_usage, tokens, len(lines)),
            calls_without_usage=sum(
                record["calls_without_usage"]
                for record in (*run.ingest_usage, *answer_usage)
                if record is not None
            ),
        ),
    )


def compare(base: RunDir, others: Sequence[RunDir]) -> Comparison:
    """Each of ``others`` against ``base``.

    Raises ``CompareError`` for a run that cannot be read and ``RefusedError`` for one that has
    unfinished questions or differs from the base in benchmark, questions or judge.
    """
    first = _read(base)
    read = [_read(run) for run in others]
    for run in (first, *read):
        _check_finished(run)
    for run in read:
        _check_comparable(first, run)
    return Comparison(
        benchmark=first.manifest["benchmark"],
        questions=len(first.lines),
        base=_report(first),
        runs=tuple(
            Against(
                run=_report(run),
                warnings=_warnings(first, run),
                accuracy=_rows(first, run, _correct, binary=True),
                errors_as_wrong=_rows(first, run, _correct_or_failed, binary=True),
                token_f1=_rows(first, run, lambda line: line.token_f1, binary=False),
            )
            for run in read
        ),
    )


# --- Markdown -----------------------------------------------------------------


def _cell(text: object) -> str:
    """Untrusted text as part of a line: printable, and unable to form Markdown or HTML."""
    shown = "".join(c if c.isprintable() else "?" for c in clean(text))
    for char in "\\`*_[]<>|#":
        shown = shown.replace(char, f"\\{char}")
    return shown


def _value(value: float | None, spec: str = ".3f") -> str:
    return "n/a" if value is None else format(value, spec)


def _interval(estimate: Estimate) -> str:
    if estimate.low is None or estimate.high is None:
        return "none: fewer than 2 clusters"
    return f"[{estimate.low:+.3f}, {estimate.high:+.3f}]"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = [header, ["---"] * len(header), *rows]
    return [f"| {' | '.join(line)} |" for line in lines] + [""]


def _score_table(rows: Sequence[Row], score: str, *, binary: bool) -> list[str]:
    header = ["questions", "N", "G", f"base {score}", f"run {score}", "difference", "95% interval"]
    body = []
    for row in rows:
        cells = [
            _cell(row.label),
            str(row.estimate.n),
            str(row.estimate.clusters),
            _value(row.base),
            _value(row.run),
            _value(row.estimate.difference, "+.3f"),
            _interval(row.estimate),
        ]
        if binary:
            cells += [str(row.wins), str(row.losses)]
        body.append(cells)
    return _table(header + (["wins", "losses"] if binary else []), body)


def _listed(ids: Sequence[str]) -> str:
    if not ids:
        return "0"
    shown = ", ".join(_cell(item_id) for item_id in ids[:_MAX_LISTED])
    more = len(ids) - _MAX_LISTED
    return f"{len(ids)} ({shown}{f', and {more} more' if more > 0 else ''})"


def render_markdown(comparison: Comparison) -> str:
    reports = [comparison.base, *(against.run for against in comparison.runs)]
    names = ["base", *(f"run {i}" for i in range(1, len(reports)))]
    out = [
        f"# Comparison on {_cell(comparison.benchmark)} ({comparison.questions} questions)",
        "",
    ]
    out += [
        f"- {name}: {_cell(report.system)}, {_cell(report.path)}"
        for name, report in zip(names, reports, strict=True)
    ]
    out += [
        "",
        "Differences are run minus base over paired questions (N), with 95% t intervals "
        "clustered by conversation (G clusters).",
        "",
    ]
    for name, against in zip(names[1:], comparison.runs, strict=True):
        out += [f"## {name} against base", ""]
        out += [f"**Warning:** {warning}." for warning in against.warnings]
        out += [""] if against.warnings else []
        out += ["### Judge accuracy (questions with a verdict in both runs)", ""]
        out += _score_table(against.accuracy, "accuracy", binary=True)
        out += ["### Judge accuracy with system errors counted as wrong", ""]
        out += _score_table(against.errors_as_wrong, "accuracy", binary=True)
        out += ["### Token F1 (questions scored in both runs)", ""]
        out += _score_table(against.token_f1, "F1", binary=False)
    out += ["## Questions without a usable verdict", ""]
    for name, report in zip(names, reports, strict=True):
        out += [
            f"- {name}: errors {_listed(report.errors)}; "
            f"judge errors {_listed(report.judge_errors)}; "
            f"unreadable verdicts {_listed(report.unreadable)}; "
            f"not judged {_listed(report.unjudged)}"
        ]
    out += ["", "## Costs", ""]
    out += _table(
        [
            "run",
            "ingest seconds",
            "P50 latency (s)",
            "P95 latency (s)",
            "ingest calls/question",
            "ingest tokens/question",
            "answer calls/question",
            "answer tokens/question",
            "calls without token counts",
        ],
        [
            [
                name,
                _value(costs.ingest_seconds, ".1f"),
                _value(costs.latency_p50_seconds),
                _value(costs.latency_p95_seconds),
                _value(costs.ingest_calls_per_question, ".2f"),
                _value(costs.ingest_tokens_per_question, ".1f"),
                _value(costs.answer_calls_per_question, ".2f"),
                _value(costs.answer_tokens_per_question, ".1f"),
                str(costs.calls_without_usage),
            ]
            for name, costs in zip(names, (report.costs for report in reports), strict=True)
        ],
    )
    return "\n".join(out)
