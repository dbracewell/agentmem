"""A run directory: the only code that reads or writes one (architecture §13.1, ADR-0016).

``manifest.json``
    Written at the start with ``status: "running"``, then ``"complete"`` or ``"incomplete"``.
``results/<benchmark>.jsonl``
    One line per question, appended as it is answered; in dataset order once the run completes.
    A resumed run replaces the line of a question that it tries again.
``ingests.jsonl``
    One line per ingest.
``summary.json``
    Computed from the files above (``agentmem.eval.summary``).

Nothing is read or written through a symbolic link below the run directory.
"""

import errno
import json
import os
import secrets
import stat
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import IO, Any

_MODE = 0o644
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_MAX_READ_BYTES = 512 * 1024 * 1024


class RunDir:
    """One run directory, begun with ``start`` or continued with ``resume``.

    The readers work on any run.
    """

    def __init__(self, path: Path) -> None:
        self.path = path

    @property
    def manifest_path(self) -> Path:
        return self.path / "manifest.json"

    @property
    def ingests_path(self) -> Path:
        return self.path / "ingests.jsonl"

    @property
    def summary_path(self) -> Path:
        return self.path / "summary.json"

    def results_path(self, benchmark: str) -> Path:
        if benchmark in ("", ".", "..") or Path(benchmark).name != benchmark:
            raise ValueError(f"not a benchmark name: {benchmark!r}")
        results = self.path / "results"
        _refuse_symlink(results)
        return results / f"{benchmark}.jsonl"

    def check_links(self, benchmark: str) -> None:
        """Raise ``OSError`` if a file of a run of ``benchmark`` is a symbolic link."""
        results = self.results_path(benchmark)
        for path in (self.manifest_path, self.ingests_path, self.summary_path, results):
            _refuse_symlink(path)

    def holds_run(self) -> bool:
        """Whether any file of a run, of whatever benchmark, is already here."""
        files = (self.manifest_path, self.ingests_path, self.summary_path)
        return any(path.exists() or path.is_symlink() for path in files) or any(
            (self.path / "results").glob("*.jsonl")
        )

    # --- Writing ----------------------------------------------------------------

    def start(self, manifest: Mapping[str, Any]) -> None:
        """Make the directory ready for a new run, replacing the files of an earlier one.

        Raises ``OSError``, before anything is changed, if a file of the run is a symbolic link.
        """
        self.check_links(manifest["benchmark"])
        results = self.results_path(manifest["benchmark"])
        results.parent.mkdir(parents=True, exist_ok=True)
        # An old summary must not be left beside the new run's lines.
        self.summary_path.unlink(missing_ok=True)
        self.write_manifest(manifest)
        for path in (results, self.ingests_path):
            with _open_private(path, os.O_TRUNC):
                pass

    def resume(self, manifest: Mapping[str, Any]) -> None:
        """Make an earlier run ready to go on: keep its lines, drop one cut off by a crash."""
        self.check_links(manifest["benchmark"])
        results = self.results_path(manifest["benchmark"])
        results.parent.mkdir(parents=True, exist_ok=True)
        self.summary_path.unlink(missing_ok=True)
        self.write_manifest(manifest)
        for path in (results, self.ingests_path):
            lines = _read_lines(path) if path.exists() else []
            _replace(path, "".join(f"{text}\n" for text in lines))

    def write_manifest(self, manifest: Mapping[str, Any]) -> None:
        _replace(self.manifest_path, _json_document(manifest))

    def write_summary(self, summary: Mapping[str, Any]) -> None:
        _replace(self.summary_path, _json_document(summary))

    def append_result(self, line: Mapping[str, Any]) -> None:
        _append(self.results_path(self.read_manifest()["benchmark"]), line)

    def replace_result(self, line: Mapping[str, Any]) -> None:
        """Atomically put ``line`` in place of the line with the same ``index``."""
        path = self.results_path(self.read_manifest()["benchmark"])
        new = json.dumps(line, ensure_ascii=False)
        lines = [
            new if json.loads(text)["index"] == line["index"] else text
            for text in _read_lines(path)
        ]
        _replace(path, "".join(f"{text}\n" for text in lines))

    def write_results(self, lines: Iterable[Mapping[str, Any]]) -> None:
        """Atomically replace the results file with ``lines``."""
        path = self.results_path(self.read_manifest()["benchmark"])
        _replace(path, "".join(f"{json.dumps(line, ensure_ascii=False)}\n" for line in lines))

    def append_ingest(self, record: Mapping[str, Any]) -> None:
        _append(self.ingests_path, record)

    def order_results(self) -> None:
        """Atomically replace the results file with the same lines in dataset order."""
        path = self.results_path(self.read_manifest()["benchmark"])
        lines = sorted(_read_lines(path), key=lambda text: json.loads(text)["index"])
        _replace(path, "".join(f"{text}\n" for text in lines))

    # --- Reading ----------------------------------------------------------------

    def read_manifest(self) -> dict[str, Any]:
        with _open_read(self.manifest_path) as file:
            manifest: dict[str, Any] = json.load(file)
        return manifest

    def read_results(self) -> list[dict[str, Any]]:
        path = self.results_path(self.read_manifest()["benchmark"])
        return [json.loads(text) for text in _read_lines(path)]

    def read_ingests(self) -> list[dict[str, Any]]:
        return [json.loads(text) for text in _read_lines(self.ingests_path)]


def _refuse_symlink(path: Path) -> None:
    if path.is_symlink():
        raise OSError(f"refusing to use the symbolic link {path}")


def _open_private(path: Path, flags: int) -> IO[str]:
    """Open ``path`` for writing, never through a symbolic link."""
    _refuse_symlink(path)
    handle = os.open(path, os.O_WRONLY | os.O_CREAT | _NOFOLLOW | flags, _MODE)
    return os.fdopen(handle, "w", encoding="utf-8")


def write_json(path: Path, data: Mapping[str, Any]) -> None:
    """Atomically write ``data`` to ``path``, never through a symbolic link."""
    _replace(path, _json_document(data))


def _open_read(path: Path) -> IO[bytes]:
    """Open a regular file of bounded size, never through a symbolic link."""
    _refuse_symlink(path)
    # Not blocking, so that a named pipe is refused below instead of waited for.
    handle = os.open(path, os.O_RDONLY | _NOFOLLOW | _NONBLOCK)
    try:
        status = os.fstat(handle)
        if not stat.S_ISREG(status.st_mode):
            raise OSError(errno.EINVAL, "not a regular file", str(path))
        if status.st_size > _MAX_READ_BYTES:
            raise OSError(errno.EFBIG, "file is too large", str(path))
        return os.fdopen(handle, "rb")
    except BaseException:
        os.close(handle)
        raise


def read_whole_lines(path: Path) -> list[bytes]:
    """The lines of a file in which a cut-off last line is an error (``ValueError``)."""
    with _open_read(path) as file:
        data = file.read()
    if data and not data.endswith(b"\n"):
        raise ValueError("the last line is incomplete")
    return data.split(b"\n")[:-1]


def append_line(path: Path, record: Mapping[str, Any] | None) -> None:
    """Append ``record`` as a JSON line, never through a symbolic link.

    ``None`` appends nothing: it only checks that the file can be written, creating it if needed.
    """
    if record is None:
        with _open_private(path, os.O_APPEND):
            pass
    else:
        _append(path, record)


def _read_lines(path: Path) -> list[str]:
    """The complete lines of a JSON Lines file; a line cut off by a crash is left out."""
    with _open_read(path) as file:
        # Bytes, as a cut-off line may end inside a character. And not str.splitlines(): JSON
        # text may hold U+2028 and other characters that it splits on.
        data = file.read()
    return [line.decode("utf-8") for line in data.split(b"\n")[:-1]]


def _json_document(data: Mapping[str, Any]) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def _append(path: Path, record: Mapping[str, Any]) -> None:
    text = json.dumps(record, ensure_ascii=False) + "\n"
    with _open_private(path, os.O_APPEND) as file:
        file.write(text)


def _replace(path: Path, text: str) -> None:
    """Write ``text`` to a new file beside ``path``, then rename it over ``path``."""
    _refuse_symlink(path)
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    try:
        with _open_private(temporary, os.O_EXCL) as file:
            file.write(text)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
