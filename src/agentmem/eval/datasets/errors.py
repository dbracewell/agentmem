"""Errors shared by the dataset loaders."""

from pathlib import Path

from pydantic import ValidationError


class DatasetError(ValueError):
    """A dataset file is missing or has a malformed entry."""

    def __init__(
        self, path: Path, reason: str, *, line: int | None = None, entry: str | None = None
    ) -> None:
        self.path = path
        self.reason = reason
        self.line = line
        self.entry = entry
        where = str(path)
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
