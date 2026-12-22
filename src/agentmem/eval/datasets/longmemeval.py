"""The LongMemEval benchmark (https://github.com/xiaowu0162/LongMemEval, MIT licence).

Each question has its own history of chat sessions. One session becomes one ``BenchInput``.
"""

from collections.abc import Iterator
from itertools import islice
from pathlib import Path

import httpx

from agentmem.eval.datasets._common import (
    DATA_DIR,
    DatasetError,
    check_limit,
    describe,
    download_file,
    iter_json_array,
    parse_time,
)
from agentmem.eval.datasets.errors import clean
from agentmem.eval.types import BenchInput, BenchItem
from agentmem.models import QueryType

_FILES = {
    "oracle": "longmemeval_oracle.json",  # only the sessions that hold the evidence
    "s": "longmemeval_s_cleaned.json",
    "m": "longmemeval_m_cleaned.json",
}
_BASE_URL = "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/"
_MAX_BYTES = 4 * 1024**3

DEFAULT_PATH = DATA_DIR / "longmemeval" / _FILES["s"]

_QUERY_TYPES = {
    "single-session-user": QueryType.FACTUAL,
    "single-session-assistant": QueryType.FACTUAL,
    "single-session-preference": QueryType.FACTUAL,
    "knowledge-update": QueryType.FACTUAL,
    "temporal-reasoning": QueryType.TEMPORAL,
    # Combines facts from several sessions, which no single query class covers.
    "multi-session": QueryType.HYBRID,
}

_HOW_TO_DOWNLOAD = (
    "Download it from the repository root with: uv run python -c "
    '"from agentmem.eval.datasets import longmemeval; longmemeval.download()" '
    "(variant 's'; also 'oracle' or 'm')."
)

SHA256: dict[str, str] = {
    "oracle": "821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c",
    "s": "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442",
    "m": "9d79e5524794a2e6900a3aa9cb7d9152c5a3e8319c9a87c25494ba1eacee495f",
}
"""Pinned SHA-256 per variant, computed from the verified local files."""


def download(
    variant: str = "s",
    *,
    base_dir: Path = Path("."),
    transport: httpx.BaseTransport | None = None,
) -> Path:
    """Download one variant to ``base_dir/eval/data/longmemeval/`` and return its path."""
    if variant not in _FILES:
        raise ValueError(f"unknown variant {variant!r}; choose one of {', '.join(_FILES)}")
    name = _FILES[variant]
    try:
        pin = SHA256[variant]
    except KeyError:
        raise DatasetError(
            f"no SHA-256 pin for variant {variant!r}; refusing to download"
        ) from None
    return download_file(
        _BASE_URL + name,
        Path("longmemeval") / name,
        base_dir=base_dir,
        max_bytes=_MAX_BYTES,
        transport=transport,
        sha256=pin,
    )


def load(path: str | Path = DEFAULT_PATH, limit: int | None = None) -> Iterator[BenchItem]:
    """The first ``limit`` questions in the file (all of them with ``None``).

    A missing or unreadable file is reported at the call, a malformed record when it is reached.
    """
    check_limit(limit)
    path = Path(path)
    if not path.is_file():  # report a missing file at the call, not at the first next()
        raise DatasetError(f"no dataset file at {path}. {_HOW_TO_DOWNLOAD}")
    records = iter_json_array(path, _HOW_TO_DOWNLOAD)
    return (_item(path, index, record) for index, record in enumerate(islice(records, limit)))


def _item(path: Path, index: int, record: dict) -> BenchItem:
    try:
        item_id = record["question_id"]
        kind = record["question_type"]
        if kind not in _QUERY_TYPES:
            raise DatasetError(
                f"{path}: record {index} has unknown question_type {clean(kind, 80)!r}; "
                f"known types: {', '.join(_QUERY_TYPES)}"
            )
        sessions = zip(
            record["haystack_session_ids"],
            record["haystack_dates"],
            record["haystack_sessions"],
            strict=True,
        )
        inputs = []
        for session_id, date, turns in sessions:
            text = "\n".join(
                f"{turn['role']}: {turn['content']}" for turn in turns if turn["content"].strip()
            )
            if text:
                inputs.append(BenchInput(text=text, at=_time(date), source=session_id))
        asked = _time(record["question_date"])
        return BenchItem(
            item_id=item_id,
            inputs=sorted(inputs, key=lambda item: item.at),
            # Systems get no other way to resolve "how long ago" than the question itself.
            question=f"{record['question']} (asked on {asked:%Y-%m-%d})",
            gold_answer=str(record["answer"]),
            query_type=_QUERY_TYPES[kind],
            category=kind,
            # "_abs" questions have no answer in the history, so no update to get right.
            tests_update=kind == "knowledge-update" and not item_id.endswith("_abs"),
        )
    except DatasetError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise DatasetError(f"{path}: record {index} is malformed: {describe(error)}") from error


def _time(text: str):
    """Parse ``2023/05/20 (Sat) 02:21``; the weekday is redundant."""
    date, _weekday, clock = text.split()
    return parse_time(f"{date} {clock}", "%Y/%m/%d %H:%M")
