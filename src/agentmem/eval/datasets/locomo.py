"""The LoCoMo benchmark (https://github.com/snap-research/locomo).

The data is licensed CC BY-NC 4.0 (non-commercial use only). Each conversation has many
questions. One session becomes one ``BenchInput``, shared by all questions of its conversation.
"""

import re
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
    parse_time,
    read_records,
)
from agentmem.eval.types import BenchInput, BenchItem
from agentmem.models import QueryType

_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
_MAX_BYTES = 100 * 1024**2

DEFAULT_PATH = DATA_DIR / "locomo" / "locomo10.json"

_ADVERSARIAL = 5
NO_ANSWER = "No information available"
"""The gold answer of adversarial questions, which the conversation does not answer."""

_CATEGORIES = {
    1: ("multi-hop", QueryType.HYBRID),
    2: ("temporal", QueryType.TEMPORAL),
    3: ("open-domain", QueryType.HYBRID),  # inference
    4: ("single-hop", QueryType.FACTUAL),
    _ADVERSARIAL: ("adversarial", QueryType.FACTUAL),
}

_HOW_TO_DOWNLOAD = (
    "Download it (CC BY-NC 4.0, non-commercial use) from the repository root with: "
    'uv run python -c "from agentmem.eval.datasets import locomo; locomo.download()"'
)

SHA256: str | None = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
"""Pinned SHA-256 of the download, computed from the verified local file."""


def download(*, base_dir: Path = Path("."), transport: httpx.BaseTransport | None = None) -> Path:
    """Download the data to ``base_dir/eval/data/locomo/`` and return its path."""
    return download_file(
        _URL,
        Path("locomo") / "locomo10.json",
        base_dir=base_dir,
        max_bytes=_MAX_BYTES,
        transport=transport,
        sha256=SHA256,
    )


def load(path: str | Path = DEFAULT_PATH, limit: int | None = None) -> Iterator[BenchItem]:
    """The first ``limit`` questions in the file (all of them with ``None``).

    A missing or unreadable file is reported at the call, a malformed record when it is reached.
    """
    check_limit(limit)
    path = Path(path)
    records = read_records(path, _HOW_TO_DOWNLOAD)
    return islice(_items(path, records), limit)


def _items(path: Path, records: list) -> Iterator[BenchItem]:
    for index, record in enumerate(records):
        try:
            sample_id = record["sample_id"]
            inputs = _inputs(sample_id, record["conversation"])
            for number, qa in enumerate(record["qa"]):
                category = qa["category"]
                name, query_type = _CATEGORIES[category]
                yield BenchItem(
                    item_id=f"{sample_id}-q{number}",
                    inputs=inputs,
                    question=qa["question"],
                    gold_answer=NO_ANSWER if category == _ADVERSARIAL else str(qa["answer"]),
                    query_type=query_type,
                    group=sample_id,
                    category=name,
                )
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise DatasetError(
                f"{path}: conversation {index} is malformed: {describe(error)}"
            ) from error


def _inputs(sample_id: str, conversation: dict) -> tuple[BenchInput, ...]:
    numbers = sorted(
        int(match[1]) for key in conversation if (match := re.fullmatch(r"session_(\d+)", key))
    )
    inputs = []
    for number in numbers:
        turns = conversation[f"session_{number}"]
        if not turns:
            continue
        date = conversation[f"session_{number}_date_time"]
        inputs.append(
            BenchInput(
                text="\n".join(_line(turn) for turn in turns),
                at=parse_time(date, "%I:%M %p on %d %B, %Y"),
                source=f"{sample_id}/session_{number}",
            )
        )
    return tuple(sorted(inputs, key=lambda item: item.at))


def _line(turn: dict) -> str:
    line = f"{turn['speaker']}: {turn['text']}"
    if caption := turn.get("blip_caption"):
        line += f" [shares an image: {caption}]"
    return line
