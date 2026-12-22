"""Reading and downloading shared by the benchmark loaders.

Downloads go over HTTPS only, into ``eval/data/`` (gitignored): benchmarks are not committed
(architecture §8).
"""

import codecs
import hashlib
import json
import os
import tempfile
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from agentmem.eval.datasets.errors import DatasetError, clean

__all__ = [
    "DATA_DIR",
    "DatasetError",
    "check_limit",
    "describe",
    "download_file",
    "iter_json_array",
    "parse_time",
    "read_records",
]

DATA_DIR = Path("eval") / "data"
_MAX_DETAIL = 200
_NETWORK_HINT = "check the network connection and try again, or download the file by hand"


def describe(error: Exception) -> str:
    """A short, single-line account of ``error``, safe to put in a message or a log."""
    return clean(f"{type(error).__name__}: {error}", _MAX_DETAIL)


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


_BLOCK_CHARS = 1 << 20
_WHITESPACE = " \t\n\r"
_NUMBER_TAIL = ".eE+-"  # raw_decode stops before these when the rest of a number is unread


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def iter_json_array(
    path: Path, how_to_download: str, *, block_chars: int = _BLOCK_CHARS
) -> Iterator[Any]:
    """The elements of the top-level JSON array in ``path``, one at a time.

    Reads the file in blocks and decodes each element with ``raw_decode``, so only one element
    (plus one block) is in memory. Bad input raises ``DatasetError`` naming the path and the
    character offset. The file is read lazily: stopping early stops reading.
    """
    if block_chars < 1:
        raise ValueError("block_chars must be positive")
    if not path.is_file():
        raise DatasetError(f"no dataset file at {path}. {how_to_download}")
    decoder = json.JSONDecoder()
    try:
        file = path.open("rb")
    except OSError as error:
        raise DatasetError(f"cannot read {path}: {describe(error)}. {how_to_download}") from error

    def fail(reason: str, offset: int) -> DatasetError:
        return DatasetError(
            f"{path} is not a JSON array: {reason} at offset {offset}. {how_to_download}"
        )

    with file:
        buffer = ""
        start = 0  # position in ``buffer``
        base = 0  # file offset of buffer[0]
        eof = False
        grow = block_chars
        byte_offset = 0  # bytes read so far, for decoding errors
        utf8 = codecs.getincrementaldecoder("utf-8")()

        def fill() -> bool:
            """Read more into ``buffer``; False at the end of the file."""
            nonlocal buffer, start, base, eof, grow
            if eof:
                return False
            nonlocal byte_offset
            try:
                raw = file.read(grow)
            except OSError as error:
                raise DatasetError(
                    f"cannot read {path}: {describe(error)}. {how_to_download}"
                ) from error
            try:
                block = utf8.decode(raw, final=not raw)
            except UnicodeDecodeError as error:
                raise DatasetError(
                    f"{path} is not valid UTF-8: {error.reason} at byte offset "
                    f"{byte_offset + error.start}. {how_to_download}"
                ) from error
            byte_offset += len(raw)
            if not raw:
                eof = True
                return False
            if not block:
                return fill()
            buffer = buffer[start:] + block
            base += start
            start = 0
            return True

        def skip_space() -> bool:
            """Move ``start`` to the next non-space character; False at the end of the file."""
            nonlocal start
            while True:
                while start < len(buffer) and buffer[start] in _WHITESPACE:
                    start += 1
                if start < len(buffer):
                    return True
                if not fill():
                    return False

        if not skip_space():
            raise fail("the file is empty", base + start)
        if buffer[start] != "[":
            raise fail("the top level is not an array", base + start)
        start += 1
        first = True
        while True:
            if not skip_space():
                raise fail("the array is not closed (truncated file)", base + start)
            if buffer[start] == "]":
                start += 1
                break
            if not first:
                if buffer[start] != ",":
                    raise fail("expected ',' or ']'", base + start)
                start += 1
                if not skip_space():
                    raise fail("the array is not closed (truncated file)", base + start)
            first = False
            grow = block_chars
            while True:
                try:
                    value, end = decoder.raw_decode(buffer, start)
                except json.JSONDecodeError as error:
                    if fill():
                        grow *= 2
                        continue
                    raise fail(f"invalid JSON ({error.msg})", base + error.pos) from error
                except ValueError as error:  # e.g. an integer over the digit limit
                    raise fail(f"invalid JSON value ({describe(error)})", base + start) from error
                except RecursionError as error:
                    raise fail("JSON nested too deeply", base + start) from error
                tail = buffer[end:]
                if (not tail or (_is_number(value) and not tail.strip(_NUMBER_TAIL))) and fill():
                    # A number may continue in the next block; decode again.
                    grow *= 2
                    continue
                start = end
                break
            yield value
        # Only whitespace may follow the closing bracket.
        if skip_space():
            raise fail("unexpected data after the array", base + start)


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
    sha256: str | None = None,
) -> Path:
    """Fetch ``url`` to ``base_dir/eval/data/relative``, replacing it only once complete.

    ``relative`` must stay below ``eval/data`` (``ValueError`` otherwise). With ``sha256`` set,
    the download must match that digest before it replaces anything.
    """
    root = (base_dir / DATA_DIR).resolve()
    target = base_dir / DATA_DIR / relative
    resolved = target.resolve()
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or resolved == root
        or not resolved.is_relative_to(root)
    ):
        raise ValueError(f"{clean(relative)!r} is not a path below {DATA_DIR}")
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
            if response.status_code != 200:
                raise DatasetError(
                    f"cannot download {url}: HTTP status {response.status_code}; {_NETWORK_HINT}"
                )
            digest = hashlib.sha256()
            with tempfile.NamedTemporaryFile(
                dir=target.parent, suffix=".part", delete=False
            ) as file:
                partial = Path(file.name)
                size = 0
                for block in response.iter_bytes():
                    size += len(block)
                    if size > max_bytes:
                        raise DatasetError(f"{url} is larger than {max_bytes} bytes")
                    digest.update(block)
                    file.write(block)
        if sha256 is not None and digest.hexdigest() != sha256.lower():
            raise DatasetError(f"{url} does not match its pinned SHA-256; it was discarded")
        os.replace(partial, target)
    except (OSError, httpx.HTTPError, httpx.InvalidURL) as error:
        raise DatasetError(f"cannot download {url}: {describe(error)}; {_NETWORK_HINT}") from error
    finally:
        if partial is not None:
            partial.unlink(missing_ok=True)
    return target
