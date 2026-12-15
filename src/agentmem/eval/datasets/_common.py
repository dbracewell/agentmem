"""Reading and downloading shared by the benchmark loaders.

Downloads go over HTTPS only, into ``eval/data/`` (gitignored): benchmarks are not committed
(architecture §8).
"""

import json
import os
import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import httpx

DATA_DIR = Path("eval") / "data"
_MAX_DETAIL = 200


class DatasetError(Exception):
    """A benchmark file is missing or unreadable, or could not be downloaded."""


def describe(error: Exception) -> str:
    """A short, single-line account of ``error``, safe to put in a message or a log."""
    text = f"{type(error).__name__}: {error}"
    return re.sub(r"[\x00-\x1f\x7f-\x9f]+", " ", text)[:_MAX_DETAIL]


def read_records(path: Path, how_to_download: str) -> list:
    """The JSON list in the dataset file at ``path``."""
    if not path.is_file():
        raise DatasetError(f"no dataset file at {path}. {how_to_download}")
    try:
        with path.open(encoding="utf-8") as file:
            records = json.load(file)
    except (OSError, ValueError, RecursionError) as error:
        raise DatasetError(f"cannot read {path}: {describe(error)}. {how_to_download}") from error
    if not isinstance(records, list):
        raise DatasetError(f"{path} does not hold a JSON list. {how_to_download}")
    return records


def check_limit(limit: int | None) -> None:
    if limit is not None and limit < 0:
        raise ValueError("limit must not be negative")


def parse_time(text: str, layout: str) -> datetime:
    """A dataset timestamp. The benchmarks give no time zone, so it is read as UTC."""
    return datetime.strptime(text, layout).replace(tzinfo=UTC)


def _require_https(request: httpx.Request) -> None:
    # Runs before every request, so a redirect cannot downgrade the connection.
    if request.url.scheme != "https":
        raise DatasetError("refusing to download over a connection that is not HTTPS")


def download_file(
    url: str,
    relative: Path,
    *,
    base_dir: Path,
    max_bytes: int,
    transport: httpx.BaseTransport | None = None,
) -> Path:
    """Fetch ``url`` to ``base_dir/eval/data/relative``, replacing it only once complete."""
    target = base_dir / DATA_DIR / relative
    partial: Path | None = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with (
            httpx.Client(
                transport=transport,
                follow_redirects=True,
                timeout=60.0,
                event_hooks={"request": [_require_https]},
            ) as client,
            client.stream("GET", url) as response,
        ):
            response.raise_for_status()
            with tempfile.NamedTemporaryFile(
                dir=target.parent, suffix=".part", delete=False
            ) as file:
                partial = Path(file.name)
                size = 0
                for block in response.iter_bytes():
                    size += len(block)
                    if size > max_bytes:
                        raise DatasetError(f"{url} is larger than {max_bytes} bytes")
                    file.write(block)
        os.replace(partial, target)
    except (OSError, httpx.HTTPError) as error:
        raise DatasetError(f"cannot download {url}: {describe(error)}") from error
    finally:
        if partial is not None:
            partial.unlink(missing_ok=True)
    return target
