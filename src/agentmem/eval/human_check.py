"""The blind human check of the judge (architecture §13.7).

``write_sample`` draws judged answers from finished runs into ``answers.csv``, which a person fills
in without knowing which system wrote an answer; ``key.json`` beside it records that. ``agreement``
compares the filled file with the judge's verdicts. Run directories are read through ``RunDir``.
"""

import csv
import io
import json
import os
import random
import stat
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentmem.eval.datasets.errors import clean
from agentmem.eval.runs import RunDir
from agentmem.eval.types import Verdict

ANSWERS_FILE = "answers.csv"
KEY_FILE = "key.json"
COLUMNS = ("sample_id", "question", "reference", "answer", "human_verdict")

_JUDGED = (Verdict.CORRECT.value, Verdict.INCORRECT.value)
# The characters that make a spreadsheet read a cell as a formula, with their full-width forms.
_FORMULA_STARTS = ("=", "+", "-", "@", "\uff1d", "\uff0b", "\uff0d", "\uff20")
_CONTROL_STARTS = ("\t", "\r", "\n")
_MAX_BYTES = 32 * 1024 * 1024
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_NONBLOCK = getattr(os, "O_NONBLOCK", 0)


class HumanCheckError(Exception):
    """A run or a sample file is missing, unreadable or not in the expected form."""


class SampleUsageError(HumanCheckError):
    """The request cannot be met as given, for example because the output already exists."""


@dataclass(frozen=True)
class Score:
    """Human against judge over ``compared`` answers; ``None`` where a number is undefined."""

    compared: int
    agreement: float | None
    kappa: float | None


@dataclass(frozen=True)
class Agreement:
    overall: Score
    systems: dict[str, Score]
    empty: int


@dataclass(frozen=True)
class _Candidate:
    run: str
    started_at: str | None
    item_id: str
    question: str
    reference: str
    answer: str
    verdict: str


def write_sample(runs: Sequence[Path], n: int, seed: int, out: Path) -> None:
    """Draw ``n`` judged answers, equally from ``runs``, and write them into ``out``.

    The shares differ by at most one when ``n`` is not a multiple of the number of runs. The same
    runs, ``n`` and ``seed`` give the same files. Existing files are never overwritten.
    """
    answers, key = out / ANSWERS_FILE, out / KEY_FILE
    for path in (answers, key):
        if path.exists() or path.is_symlink():
            raise SampleUsageError(f"{path} already exists; choose another --out directory")
    resolved = [run.resolve() for run in runs]
    if len(set(resolved)) != len(resolved):
        raise SampleUsageError("a run is named more than once")
    if n < len(runs):
        raise SampleUsageError(f"--n must be at least the number of runs ({len(runs)})")

    pools = [_candidates(run) for run in resolved]
    rng = random.Random(seed)  # noqa: S311 - a reproducible sample, not a secret
    share, extra = divmod(n, len(pools))
    larger = set(rng.sample(range(len(pools)), extra))
    drawn: list[_Candidate] = []
    for position, pool in enumerate(pools):
        wanted = share + (position in larger)
        if len(pool) < wanted:
            raise HumanCheckError(
                f"run {runs[position]} has {len(pool)} judged answer(s), {wanted} are needed"
            )
        drawn.extend(rng.sample(pool, wanted))
    rng.shuffle(drawn)

    table = io.StringIO(newline="")
    writer = csv.writer(table, quoting=csv.QUOTE_ALL)
    writer.writerow(COLUMNS)
    samples: dict[str, dict[str, str | None]] = {}
    width = max(3, len(str(len(drawn))))
    for number, candidate in enumerate(drawn, start=1):
        sample_id = f"s{number:0{width}d}"
        cells = (candidate.question, candidate.reference, candidate.answer)
        writer.writerow([sample_id, *map(_neutralise, cells), ""])
        samples[sample_id] = {
            "run": candidate.run,
            "run_started_at": candidate.started_at,
            "item": candidate.item_id,
            "verdict": candidate.verdict,
        }
    document = json.dumps({"seed": seed, "samples": samples}, indent=2) + "\n"

    out.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    try:
        # The BOM makes spreadsheets read the file as UTF-8.
        for path, text, encoding in ((key, document, "utf-8"), (answers, table, "utf-8-sig")):
            content = text if isinstance(text, str) else text.getvalue()
            _create(path, content.encode(encoding, errors="replace"))
            created.append(path)
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise


def agreement(directory: Path) -> Agreement:
    """Compare the filled ``answers.csv`` in ``directory`` with the verdicts in ``key.json``."""
    samples = _read_key(directory / KEY_FILE)
    human = _read_answers(directory / ANSWERS_FILE)
    if human.keys() != samples.keys():
        raise HumanCheckError(
            f"{ANSWERS_FILE} and {KEY_FILE} do not hold the same sample ids "
            f"({len(samples.keys() - human.keys())} missing, "
            f"{len(human.keys() - samples.keys())} unknown)"
        )
    systems: dict[tuple[str, str | None], str] = {}
    pairs: dict[str, list[tuple[str, str]]] = {}
    empty = 0
    for sample_id, entry in samples.items():
        run = (entry["run"], entry["run_started_at"])
        if run not in systems:
            systems[run] = _system(*run)
        compared = pairs.setdefault(systems[run], [])
        verdict = human[sample_id]
        if verdict is None:
            empty += 1
        else:
            compared.append((verdict, entry["verdict"]))
    return Agreement(
        overall=_score([pair for compared in pairs.values() for pair in compared]),
        systems={system: _score(pairs[system]) for system in sorted(pairs)},
        empty=empty,
    )


def _score(pairs: Iterable[tuple[str, str]]) -> Score:
    """Agreement and Cohen's kappa of (human, judge) verdict pairs."""
    pairs = list(pairs)
    total = len(pairs)
    if not total:
        return Score(0, None, None)
    same = sum(human == judge for human, judge in pairs)
    # Chance agreement times total squared, kept in integers so that "certain" is exact.
    chance = sum(
        sum(human == verdict for human, _ in pairs) * sum(judge == verdict for _, judge in pairs)
        for verdict in _JUDGED
    )
    kappa = None if chance == total**2 else (same * total - chance) / (total**2 - chance)
    return Score(total, same / total, kappa)


def _neutralise(cell: str) -> str:
    """``cell`` as text that a spreadsheet will not evaluate."""
    cell = cell.replace("\x00", "")
    if cell.startswith(_CONTROL_STARTS) or cell.lstrip().startswith(_FORMULA_STARTS):
        return "'" + cell
    return cell


def _candidates(path: Path) -> list[_Candidate]:
    """The judged answers of the run in ``path``, ordered by item id."""
    run = RunDir(path)
    try:
        started_at = run.read_manifest().get("started_at")
        found = [
            _Candidate(
                run=str(path),
                started_at=started_at,
                item_id=_text(line, "item_id"),
                question=_text(line, "question"),
                reference=_text(line, "gold_answer"),
                answer=_text(line, "prediction"),
                verdict=line["verdict"],
            )
            for line in run.read_results()
            if line.get("error") is None and line.get("verdict") in _JUDGED
        ]
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as error:
        raise _unreadable_run(path, error) from error
    return sorted(found, key=lambda candidate: candidate.item_id)


def _text(line: dict[str, Any], key: str) -> str:
    value = line[key]
    if not isinstance(value, str):
        raise TypeError(key)
    return value


def _system(path: str, started_at: str | None) -> str:
    """The system of the run a sample was drawn from, which must not have been replaced since."""
    try:
        manifest = RunDir(Path(path)).read_manifest()
        system = str(manifest["system"])
        found = manifest.get("started_at")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as error:
        raise _unreadable_run(path, error) from error
    if found != started_at:
        raise HumanCheckError(f"run {clean(path)} was run again after the sample was drawn")
    return system


def _unreadable_run(path: Path | str, error: Exception) -> HumanCheckError:
    # Never the message of a parse error: it can quote the file.
    reason = error.strerror if isinstance(error, OSError) else None
    return HumanCheckError(f"cannot read run {clean(path)}: {reason or type(error).__name__}")


def _read_key(path: Path) -> dict[str, dict[str, Any]]:
    try:
        samples = json.loads(_read_text(path))["samples"]
        for entry in samples.values():
            _text(entry, "run")
            if entry["verdict"] not in _JUDGED:
                raise ValueError("verdict")
            if not isinstance(entry["run_started_at"], str | None):
                raise TypeError("run_started_at")
        return dict(samples)
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as error:
        raise HumanCheckError(f"{path} is not a sample key ({type(error).__name__})") from error


def _read_answers(path: Path) -> dict[str, str | None]:
    """Sample id to the human's verdict, ``None`` where the cell was left empty."""
    text = _read_text(path)
    previous = csv.field_size_limit(_MAX_BYTES)
    try:
        rows = list(csv.reader(io.StringIO(text, newline=""), strict=True))
    except csv.Error as error:
        raise HumanCheckError(f"{path} is not a CSV file: {error}") from error
    finally:
        csv.field_size_limit(previous)
    header = rows[0] if rows else []
    if "sample_id" not in header or "human_verdict" not in header:
        raise HumanCheckError(
            f"{path} needs the comma-separated columns sample_id and human_verdict"
        )
    id_column, verdict_column = header.index("sample_id"), header.index("human_verdict")
    verdicts: dict[str, str | None] = {}
    for number, row in enumerate(rows[1:], start=2):
        if not any(cell.strip() for cell in row):
            continue
        cells = row + [""] * (len(header) - len(row))
        sample_id = cells[id_column].strip()
        verdict = cells[verdict_column].strip().lower()
        if sample_id in verdicts:
            raise HumanCheckError(f"{path}: row {number} repeats a sample id")
        if verdict and verdict not in _JUDGED:
            raise HumanCheckError(
                f"{path}: row {number}: human_verdict must be {' or '.join(_JUDGED)}, or empty"
            )
        verdicts[sample_id] = verdict or None
    return verdicts


def _read_text(path: Path) -> str:
    """A regular file of bounded size, never read through a symbolic link."""
    if path.is_symlink():
        raise HumanCheckError(f"refusing to use the symbolic link {path}")
    # Not blocking, so that a named pipe is refused below instead of waited for.
    handle = os.open(path, os.O_RDONLY | _NOFOLLOW | _NONBLOCK)
    with os.fdopen(handle, "rb") as file:
        if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
            raise HumanCheckError(f"{path} is not a regular file")
        data = file.read(_MAX_BYTES + 1)
    if len(data) > _MAX_BYTES:
        raise HumanCheckError(f"{path} is too large")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise HumanCheckError(f"{path} is not UTF-8; save it as UTF-8 CSV") from error


def _create(path: Path, data: bytes) -> None:
    """Write a new private file; an existing file or link is never touched."""
    try:
        handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NOFOLLOW, 0o600)
    except FileExistsError:
        raise SampleUsageError(f"{path} already exists; choose another --out directory") from None
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(data)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
