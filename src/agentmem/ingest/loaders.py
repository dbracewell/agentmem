"""Read Markdown, PDF and code/text files into ``LoadedFile``.

The file type comes from the name. ``load_file`` raises ``LoadError`` for anything that should be
skipped, so a caller can record the reason and carry on with the next file. Undecodable bytes in
text files are replaced with U+FFFD, and line endings are normalized to ``\\n``.
"""

import codecs
import errno
import io
import os
import stat
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from agentmem.models import LoadedFile, PageSpan, SourceKind

DEFAULT_MAX_BYTES = 10_000_000
PAGE_SEPARATOR = "\n\n"

_MARKDOWN_SUFFIXES = {".md", ".markdown", ".mdown", ".mkd"}
_PDF_SUFFIXES = {".pdf"}
_TEXT_SUFFIXES = {".txt", ".text", ".rst", ".org", ".adoc", ".log"}
_CODE_SUFFIXES = set(
    ".bash .c .cc .cfg .cjs .clj .cpp .cs .css .cxx .dart .ex .exs .fish .go .gradle .h .hpp "
    ".hs .htm .html .ini .java .jl .js .json .jsx .kt .kts .lua .m .mjs .ml .php .pl .proto .py "
    ".pyi .r .rb .rs .scala .scss .sh .sql .swift .tf .toml .ts .tsx .vue .xml .yaml .yml .zig "
    ".zsh".split()
)
_CODE_NAMES = {"dockerfile", "makefile", "rakefile", "gemfile"}
_TEXT_NAMES = {"readme", "license", "changelog", "notice"}

# Control bytes that do not occur in text (tab, newlines, form feed and escape do).
_CONTROL_BYTES = bytes(set(range(32)) - {8, 9, 10, 11, 12, 13, 27}) + b"\x7f"
_MAX_CONTROL_FRACTION = 0.1
# open(O_NOFOLLOW) on a symlink fails with ELOOP (Linux, macOS) or EMLINK (FreeBSD).
# CPython defines some errno names only where the platform has them.
_SYMLINK_ERRNOS = {
    code
    for code in (getattr(errno, name, None) for name in ("ELOOP", "EMLINK"))
    if code is not None
}


class LoadError(Exception):
    """A file was not loaded; ``reason`` says why."""

    def __init__(self, path: Path, reason: str) -> None:
        super().__init__(f"{path}: {reason}")
        self.path = path
        self.reason = reason


def detect_kind(path: Path) -> SourceKind | None:
    """The kind of a file judging by its name, or ``None`` if it is not supported."""
    suffix = path.suffix.lower()
    if suffix in _MARKDOWN_SUFFIXES:
        return SourceKind.MARKDOWN
    if suffix in _PDF_SUFFIXES:
        return SourceKind.PDF
    if suffix in _CODE_SUFFIXES or path.name.lower() in _CODE_NAMES:
        return SourceKind.CODE
    if suffix in _TEXT_SUFFIXES or path.name.lower() in _TEXT_NAMES:
        return SourceKind.TEXT
    return None


def load_file(
    path: str | os.PathLike[str],
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    follow_symlinks: bool = True,
) -> LoadedFile:
    """Load one file; raise ``LoadError`` if it is unsupported or cannot be read.

    ``max_bytes`` (``settings.ingest.max_file_bytes``) limits the file size and, for PDFs, the
    size of the extracted text. With ``follow_symlinks=False`` a symbolic link is refused
    (atomically where the platform has ``O_NOFOLLOW``) with a ``LoadError``.
    """
    path = Path(path)
    kind = detect_kind(path)
    if kind is None:
        raise LoadError(path, f"unsupported file type {path.suffix or path.name!r}")
    data, mtime = _read(path, max_bytes, follow_symlinks)
    pages: list[PageSpan] = []
    metadata: dict[str, Any] = {"size_bytes": len(data)}
    if kind is SourceKind.PDF:
        text, pages = _extract_pdf(path, data, max_bytes)
    else:
        text, encoding, lossy = _decode(path, data)
        metadata.update(encoding=encoding, decode_errors=lossy)
    return LoadedFile(path=path, kind=kind, text=text, mtime=mtime, pages=pages, metadata=metadata)


def _read(path: Path, max_bytes: int, follow_symlinks: bool = True) -> tuple[bytes, datetime]:
    # Non-blocking so that a named pipe with a supported name cannot hang ingestion.
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    if not follow_symlinks:
        nofollow = getattr(os, "O_NOFOLLOW", 0)
        if nofollow:
            # Refused atomically by the kernel when the final component is a symlink.
            flags |= nofollow
        elif os.path.islink(path):
            # No O_NOFOLLOW on this platform: the pre-check is all there is.
            raise LoadError(path, "symbolic link")
    try:
        with os.fdopen(os.open(path, flags), "rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise LoadError(path, "not a regular file")
            # Read one byte past the limit: the file may be growing.
            data = handle.read(max_bytes + 1) if info.st_size <= max_bytes else None
        if data is None or len(data) > max_bytes:
            raise LoadError(path, f"file is larger than the limit of {max_bytes} bytes")
        return data, datetime.fromtimestamp(info.st_mtime, UTC)
    except (OSError, ValueError, OverflowError) as error:
        if not follow_symlinks and getattr(error, "errno", None) in _SYMLINK_ERRNOS:
            if os.path.islink(path):
                raise LoadError(path, "symbolic link") from error
        reason = getattr(error, "strerror", None) or str(error)
        raise LoadError(path, f"cannot read file: {reason}") from error


def _decode(path: Path, data: bytes) -> tuple[str, str, bool]:
    """Return the text, the encoding used and whether any bytes had to be replaced."""
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        encoding = "utf-16"
    else:
        encoding = "utf-8-sig"
        controls = len(data) - len(data.translate(None, _CONTROL_BYTES))
        if b"\0" in data or controls > len(data) * _MAX_CONTROL_FRACTION:
            raise LoadError(path, "binary content")
    try:
        text, lossy = data.decode(encoding), False
    except UnicodeDecodeError:
        text, lossy = data.decode(encoding, errors="replace"), True
    if "\0" in text:
        raise LoadError(path, "binary content")
    return text.replace("\r\n", "\n").replace("\r", "\n"), encoding.removesuffix("-sig"), lossy


def _extract_pdf(path: Path, data: bytes, max_chars: int) -> tuple[str, list[PageSpan]]:
    parts: list[str] = []
    spans: list[PageSpan] = []
    offset = 0
    # pypdf raises many unrelated exception types on damaged input, so catch them all.
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise LoadError(path, "PDF is password protected")
        for number, page in enumerate(reader.pages, start=1):
            text = _clean(page.extract_text())
            if parts:
                offset += len(PAGE_SEPARATOR)
            parts.append(text)
            spans.append(PageSpan(page=number, start_offset=offset, end_offset=offset + len(text)))
            offset += len(text)
            if offset > max_chars:
                raise LoadError(path, f"PDF text is larger than the limit of {max_chars}")
    except LoadError:
        raise
    except Exception as error:
        detail = f"{type(error).__name__}: {error}"
        raise LoadError(path, f"corrupt or unreadable PDF ({detail})") from error
    if not spans:
        raise LoadError(path, "corrupt or unreadable PDF (no pages)")
    return PAGE_SEPARATOR.join(parts), spans


def _clean(text: str) -> str:
    """Drop NULs and lone surrogates, which cannot be stored as UTF-8 text."""
    text = text.replace("\0", "").encode("utf-8", errors="replace").decode("utf-8")
    return text.replace("\r\n", "\n").replace("\r", "\n")
