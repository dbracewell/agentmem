"""Split a ``LoadedFile`` into chunks.

A file is first cut into sections, which never share a chunk, so an edit in one
section leaves the hashes of the others alone:

* Markdown: one section per ATX heading (headings in fenced code are ignored);
* PDF: one section per page;
* code: one section per definition and per unindented block after a blank line;
* text: one section per paragraph.

A section longer than the size cap is split at a blank line, line break or space,
and consecutive pieces overlap.

Chunking works on normalized text (see ``hashing.normalize_text``), so line endings
and trailing whitespace do not move chunk boundaries. ``Chunk.text`` is therefore
the normalized form of ``loaded.text[start_offset:end_offset]``.
"""

import re
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass

from agentmem.config import IngestSettings
from agentmem.ingest.hashing import LINE_BREAK, text_hash
from agentmem.models import Chunk, LoadedFile, SourceKind

_HEADING = re.compile(r" {0,3}#{1,6}(?=\s|$)")
_CLOSING_HASHES = re.compile(r"(?:^|(?<=\s))#+$")
_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")
_DEFINITION = re.compile(
    r"\s*(?:(?:export|default|pub(?:\([\w\s:]+\))?|public|private|protected|static|final"
    r"|abstract|async|unsafe)\s+)*"
    r"(?:def|class|function|func|fn|struct|enum|trait|impl|interface)\b"
)
_LEAD_IN = ("@", "#", "//", "/*", "*")
"""Line prefixes of decorators and comments that belong to the definition below them."""


@dataclass(frozen=True)
class _Section:
    start: int
    end: int
    heading: str | None = None


class _Normalized:
    """Normalized lines of a text, with the way back to offsets in the original."""

    def __init__(self, original: str) -> None:
        self.lines: list[str] = []
        self.starts: list[int] = []  # offset of each line in the normalized text
        self._origins: list[int] = []  # offset of each line in the original
        breaks = [match.span() for match in LINE_BREAK.finditer(original)]
        position = 0
        origin = 0
        for end, following in [*breaks, (len(original), len(original))]:
            line = original[origin:end].rstrip()
            self.lines.append(line)
            self.starts.append(position)
            self._origins.append(origin)
            position += len(line) + 1
            origin = following
        self.text = "\n".join(self.lines)

    def origin(self, position: int) -> int:
        line = bisect_right(self.starts, position) - 1
        return self._origins[line] + position - self.starts[line]


def chunk_file(loaded: LoadedFile, settings: IngestSettings | None = None) -> list[Chunk]:
    """Chunks of ``loaded`` in document order, none longer than ``chunk_max_chars``."""
    settings = settings or IngestSettings()
    chunks: list[Chunk] = []
    for base, end, page in _regions(loaded):
        region = _Normalized(loaded.text[base:end])
        for section in _sections(loaded.kind, region):
            for start, stop in _split(region.text, section, settings):
                text = region.text[start:stop]
                chunks.append(
                    Chunk(
                        ord=len(chunks),
                        text=text,
                        text_hash=text_hash(text),
                        start_offset=base + region.origin(start),
                        end_offset=base + region.origin(stop - 1) + 1,
                        page=page,
                        heading=section.heading,
                    )
                )
    return chunks


def _regions(loaded: LoadedFile) -> list[tuple[int, int, int | None]]:
    """``(start, end, page)`` ranges of the original text that are chunked separately."""
    if loaded.kind is SourceKind.PDF and loaded.pages:
        return [(span.start_offset, span.end_offset, span.page) for span in loaded.pages]
    return [(0, len(loaded.text), None)]


def _sections(kind: SourceKind, region: _Normalized) -> Iterator[_Section]:
    if kind is SourceKind.MARKDOWN:
        boundaries = _heading_boundaries(region.lines)
    elif kind is SourceKind.CODE:
        boundaries = dict.fromkeys(_code_boundaries(region.lines))
    elif kind is SourceKind.PDF:
        boundaries = {}
    else:
        boundaries = dict.fromkeys(_paragraph_boundaries(region.lines))
    boundaries.setdefault(0, None)

    ordered = sorted(boundaries)
    ends = [region.starts[line] for line in ordered[1:]] + [len(region.text)]
    for line, end in zip(ordered, ends, strict=True):
        yield _Section(region.starts[line], end, boundaries[line])


def _heading_boundaries(lines: list[str]) -> dict[int, str | None]:
    """Line number of each heading, mapped to its title."""
    boundaries: dict[int, str | None] = {}
    first = 0
    if lines[0] == "---" and "---" in lines[1:]:  # YAML front matter: '#' is a comment
        first = lines.index("---", 1) + 1
        boundaries[first] = None
    fence = ""
    for number in range(first, len(lines)):
        line = lines[number]
        marker = _FENCE.match(line)
        if fence:
            if marker and marker[1].startswith(fence) and not marker[2]:
                fence = ""
        elif marker and not (marker[1][0] == "`" and "`" in marker[2]):
            fence = marker[1]
        elif heading := _HEADING.match(line):
            title = _CLOSING_HASHES.sub("", line[heading.end() :].strip()).strip()
            boundaries[number] = title or None
    # Front matter that ends the file leaves a boundary past the last line.
    return {number: title for number, title in boundaries.items() if number < len(lines)}


def _paragraph_boundaries(lines: list[str]) -> Iterator[int]:
    for number in range(1, len(lines)):
        if lines[number] and not lines[number - 1]:
            yield number


def _code_boundaries(lines: list[str]) -> Iterator[int]:
    for number, line in enumerate(lines):
        if _DEFINITION.match(line):
            while number and lines[number - 1].lstrip().startswith(_LEAD_IN):
                number -= 1
            yield number
        elif number and not lines[number - 1] and line and not line[0].isspace():
            # A closing bracket ends the block above; it does not start a new one.
            if line[0] not in ")]}":
                yield number


def _split(text: str, section: _Section, settings: IngestSettings) -> Iterator[tuple[int, int]]:
    """``(start, stop)`` ranges covering a section, each at most the size cap."""
    cap, overlap = settings.chunk_max_chars, settings.chunk_overlap_chars
    start, end = section.start, section.end
    while start < end and text[start] == "\n":
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1

    previous_cut = start
    while end - start > cap:
        limit = start + cap
        # Every cut is past the previous one, so the loop always advances.
        floor = max(previous_cut + 1, start + cap // 2)
        cut = limit
        for separator in ("\n\n", "\n", " "):
            found = text.rfind(separator, floor, limit + len(separator))
            if found != -1:
                cut = found
                break
        stop = cut
        while stop > start and text[stop - 1].isspace():
            stop -= 1
        if stop > start:
            yield start, stop
        previous_cut = cut
        start = _next_start(text, start, cut, overlap)
    if start < end:
        yield start, end


def _next_start(text: str, start: int, cut: int, overlap: int) -> int:
    """Where the piece after ``text[start:cut]`` begins: up to ``overlap`` before the cut."""
    following = cut
    if overlap and cut - overlap > start:
        following = cut - overlap
        # Begin at a line or word if one starts inside the overlap.
        for separator in ("\n", " "):
            found = text.find(separator, following - 1, cut - 1)
            if found != -1:
                following = found + 1
                break
    while following < len(text) and text[following] == "\n":
        following += 1
    if following and text[following - 1] != "\n":  # mid-line: drop the leading spaces
        while following < len(text) and text[following] == " ":
            following += 1
    return following
