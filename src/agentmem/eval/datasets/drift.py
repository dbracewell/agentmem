"""The Repo and Paper Drift corpus (F-15): sources that change over time, and questions about them.

A corpus is a directory with two JSON Lines files (UTF-8, one JSON object per line, blank lines
ignored, unknown fields rejected). Times are ISO 8601 with a UTC offset, such as
``2025-03-01T09:00:00Z``.

``sources.jsonl`` holds source versions, oldest first:

- ``id``: unique name of this version.
- ``source``: the file or document that it is a version of, such as ``repo/README.md``.
- ``at``: when this version appeared. Versions of one source need different times.
- ``text``: the whole content of the source from then on.

``questions.jsonl`` holds question and answer pairs:

- ``id``: unique name of the question.
- ``at``: when it is asked. The system is given every version up to and including this time.
- ``question`` and ``answer``: the question and its gold answer.
- ``query_type``: ``factual``, ``temporal``, ``global`` or ``hybrid``.
- ``tests_update``: ``true`` if a later version changed something that the answer depends on.
- ``as_of`` (optional): the past time that the question asks about, not after ``at``. Without
  it the question asks about the state at ``at``.
"""

import json
from collections.abc import Iterator
from itertools import islice
from pathlib import Path
from typing import TypeVar

from pydantic import Field, ValidationError

from agentmem.eval.datasets.errors import DatasetError, describe, read_text
from agentmem.eval.types import BenchInput, BenchItem
from agentmem.models import Model, QueryType, UtcDatetime

SOURCES_FILE = "sources.jsonl"
QUESTIONS_FILE = "questions.jsonl"


class _SourceVersion(Model):
    id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    at: UtcDatetime
    text: str = Field(min_length=1)


class _Question(Model):
    id: str = Field(min_length=1)
    at: UtcDatetime
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    query_type: QueryType
    tests_update: bool
    as_of: UtcDatetime | None = None


_Record = TypeVar("_Record", _SourceVersion, _Question)


def load(path: str | Path, limit: int | None = None) -> Iterator[BenchItem]:
    """Yield at most ``limit`` questions of the corpus in directory ``path``, in file order.

    The whole corpus is checked before the first item; a bad line raises ``DatasetError``.
    """
    if limit is not None and limit < 0:
        raise ValueError("limit must not be negative")
    directory = Path(path)
    sources = _sources(directory / SOURCES_FILE)
    items = _items(directory / QUESTIONS_FILE, sources)
    yield from islice(items, limit)


def _records(path: Path, model: type[_Record]) -> Iterator[tuple[int, _Record]]:
    seen: set[str] = set()
    # Split on "\n" only: JSON strings may hold other line separators, such as U+2028.
    for number, line in enumerate(read_text(path).split("\n"), start=1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError as error:
            raise DatasetError(path, f"invalid JSON: {error.msg}", line=number) from error
        try:
            record = model.model_validate(data)
        except ValidationError as error:
            raise DatasetError(path, describe(error), line=number) from error
        if record.id in seen:
            raise DatasetError(path, "duplicate id", line=number, entry=record.id)
        seen.add(record.id)
        yield number, record


def _sources(path: Path) -> list[_SourceVersion]:
    versions: list[_SourceVersion] = []
    latest: dict[str, _SourceVersion] = {}
    for number, version in _records(path, _SourceVersion):
        if versions and version.at < versions[-1].at:
            raise DatasetError(path, "earlier than the line before", line=number, entry=version.id)
        previous = latest.get(version.source)
        if previous is not None and previous.at == version.at:
            raise DatasetError(
                path,
                f"same time as version {previous.id} of this source",
                line=number,
                entry=version.id,
            )
        latest[version.source] = version
        versions.append(version)
    return versions


def _items(path: Path, sources: list[_SourceVersion]) -> list[BenchItem]:
    items: list[BenchItem] = []
    for number, question in _records(path, _Question):
        known = [version for version in sources if version.at <= question.at]
        reason = None
        if not known:
            reason = "no source version exists yet at this time"
        elif question.as_of is not None and question.as_of > question.at:
            reason = "as_of is after the time the question is asked"
        elif question.tests_update and len({version.source for version in known}) == len(known):
            reason = "tests_update is true, but no source has changed by this time"
        if reason is not None:
            raise DatasetError(path, reason, line=number, entry=question.id)
        items.append(
            BenchItem(
                item_id=question.id,
                inputs=tuple(
                    BenchInput(text=version.text, at=version.at, source=version.source)
                    for version in known
                ),
                question=question.question,
                gold_answer=question.answer,
                query_type=question.query_type,
                as_of=question.as_of,
                tests_update=question.tests_update,
            )
        )
    return items
