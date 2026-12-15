"""Errors shared by the dataset loaders."""

import re
from pathlib import Path

from pydantic import ValidationError

_CONTROL = re.compile("[\x00-\x1f\x7f-\x9f\N{LINE SEPARATOR}\N{PARAGRAPH SEPARATOR}]+")
MAX_FIELD = 200
MAX_REASON = 500
MAX_MESSAGE = 600


def clean(text: object, limit: int = MAX_FIELD) -> str:
    """``text`` on one line: control characters replaced, length bounded."""
    text = _CONTROL.sub(" ", str(text))
    return text if len(text) <= limit else text[: limit - 1] + "\N{HORIZONTAL ELLIPSIS}"


class DatasetError(ValueError):
    """A dataset file is missing, malformed or could not be downloaded.

    Two forms: ``DatasetError(path, reason, line=, entry=)`` for a located problem, and
    ``DatasetError(message)`` for a ready-made message (``path`` is then ``None``).
    """

    def __init__(
        self,
        path: Path | str | object,
        reason: str | None = None,
        *,
        line: int | None = None,
        entry: str | None = None,
    ) -> None:
        if reason is None:
            message = clean(path, MAX_MESSAGE)
            self.path = None
            self.reason = message
            self.line = None
            self.entry = None
            super().__init__(message)
            return
        reason = clean(reason, MAX_REASON)
        entry = None if entry is None else clean(entry, 80)
        self.path = path
        self.reason = reason
        self.line = line
        self.entry = entry
        where = clean(path)
        if line is not None:
            where += f":{line}"
        if entry is not None:
            where += f" (entry {entry})"
        super().__init__(f"{where}: {reason}")


def describe(error: ValidationError) -> str:
    """The failed fields and why, without echoing the input."""
    return "; ".join(
        f"{'.'.join(map(str, item['loc'])) or 'entry'}: {item['msg']}" for item in error.errors()
    )


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise DatasetError(path, "not valid UTF-8") from error
    except OSError as error:
        raise DatasetError(path, f"cannot read: {error.strerror}") from error
