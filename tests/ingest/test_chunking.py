import random
from datetime import UTC, datetime

import pytest

from agentmem.config import IngestSettings
from agentmem.ingest.chunking import chunk_file
from agentmem.ingest.hashing import normalize_text, text_hash
from agentmem.models import LoadedFile, PageSpan, SourceKind

MARKDOWN = """Intro text.

# Alpha

Alpha body.

```sh
# not a heading
```

## Beta ##

Beta body.

# Gamma

Gamma body.
"""

CODE = """import os


# Says hello.
@decorator
def hello():
    first = 1

    return first


class Greeter:
    def greet(self):
        return "hi"


VALUES = [
    1,

]
"""


def load(text, kind=SourceKind.MARKDOWN, pages=()):
    return LoadedFile(
        path="file",
        kind=kind,
        text=text,
        mtime=datetime(2026, 1, 1, tzinfo=UTC),
        pages=list(pages),
    )


def settings(cap, overlap=0):
    return IngestSettings(chunk_max_chars=cap, chunk_overlap_chars=overlap)


def assert_consistent(loaded, chunks, cap):
    assert [chunk.ord for chunk in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        assert 0 < len(chunk.text) <= cap
        assert normalize_text(loaded.text[chunk.start_offset : chunk.end_offset]) == chunk.text
        assert chunk.text_hash == text_hash(chunk.text)


def test_markdown_is_split_by_heading():
    loaded = load(MARKDOWN)
    chunks = chunk_file(loaded)

    assert [chunk.heading for chunk in chunks] == [None, "Alpha", "Beta", "Gamma"]
    assert "# not a heading" in chunks[1].text
    assert all(chunk.page is None for chunk in chunks)
    assert_consistent(loaded, chunks, 1500)


def test_front_matter_comments_are_not_headings():
    chunks = chunk_file(load("---\n# comment\ntitle: x\n---\n# Real\nbody\n"))

    assert [chunk.heading for chunk in chunks] == [None, "Real"]


def test_pdf_chunks_stay_within_their_page():
    first, second = "page one " * 10, "page two " * 10
    text = f"{first}\n\n{second}"
    pages = [
        PageSpan(page=1, start_offset=0, end_offset=len(first)),
        PageSpan(page=2, start_offset=len(first) + 2, end_offset=len(text)),
    ]
    loaded = load(text, SourceKind.PDF, pages)
    chunks = chunk_file(loaded, settings(40, 10))

    assert {chunk.page for chunk in chunks} == {1, 2}
    for chunk in chunks:
        assert ("one" in chunk.text) == (chunk.page == 1)
        span = pages[chunk.page - 1]
        assert span.start_offset <= chunk.start_offset < chunk.end_offset <= span.end_offset
    assert_consistent(loaded, chunks, 40)


def test_code_is_split_at_definitions_and_top_level_blocks():
    loaded = load(CODE, SourceKind.CODE)
    texts = [chunk.text for chunk in chunk_file(loaded)]

    assert texts == [
        "import os",
        "# Says hello.\n@decorator\ndef hello():\n    first = 1\n\n    return first",
        "class Greeter:",
        '    def greet(self):\n        return "hi"',
        "VALUES = [\n    1,\n\n]",
    ]


def test_text_is_split_by_paragraph():
    chunks = chunk_file(load("one\ntwo\n\nthree\n", SourceKind.TEXT))

    assert [chunk.text for chunk in chunks] == ["one\ntwo", "three"]


@pytest.mark.parametrize("text", ["", " \r\n\t\n"])
def test_blank_file_has_no_chunks(text):
    assert chunk_file(load(text)) == []


def test_long_section_splits_at_paragraphs_and_overlaps():
    paragraphs = [f"Paragraph {i} " + "word " * 12 for i in range(6)]
    loaded = load("# Long\n\n" + "\n\n".join(paragraphs))
    chunks = chunk_file(loaded, settings(200, 40))

    assert len(chunks) > 1
    assert {chunk.heading for chunk in chunks} == {"Long"}
    for before, after in zip(chunks, chunks[1:], strict=False):
        assert before.start_offset < after.start_offset < before.end_offset
        assert before.end_offset - after.start_offset <= 40
    assert_consistent(loaded, chunks, 200)


def test_text_without_break_points_is_cut_hard():
    loaded = load("x" * 250)
    chunks = chunk_file(loaded, settings(100, 20))

    assert [(c.start_offset, c.end_offset) for c in chunks] == [(0, 100), (80, 180), (160, 250)]


@pytest.mark.parametrize("kind", list(SourceKind))
def test_random_input_respects_cap_and_loses_nothing(kind):
    rng = random.Random(0)
    tokens = ["a", "bb", "c" * 30, " ", "    ", "\n", "\n\n", "\r\n", "# ", "def ", "```", "---"]
    for _ in range(300):
        text = "".join(rng.choice(tokens) for _ in range(rng.randint(0, 60)))
        cap = rng.randint(1, 50)
        loaded = load(text, kind)
        chunks = chunk_file(loaded, settings(cap, rng.randrange(cap)))

        assert_consistent(loaded, chunks, cap)
        covered = {i for c in chunks for i in range(c.start_offset, c.end_offset)}
        assert all(i in covered for i, char in enumerate(text) if not char.isspace())


@pytest.mark.parametrize(
    ("kind", "text", "old", "new"),
    [
        (SourceKind.MARKDOWN, MARKDOWN, "Alpha body.", "Alpha body, now much longer. " * 100),
        (SourceKind.CODE, CODE, "first = 1", "first = 2\n    second = 3"),
        (SourceKind.TEXT, "one\n\ntwo\n\nthree", "two", "TWO\nand more"),
    ],
)
def test_editing_one_section_keeps_other_hashes(kind, text, old, new):
    before = [c.text_hash for c in chunk_file(load(text, kind))]
    after = [c.text_hash for c in chunk_file(load(text.replace(old, new), kind))]

    changed = set(before) - set(after)
    assert len(changed) == 1
    assert set(before) - changed <= set(after)


def test_hash_ignores_line_endings_and_trailing_whitespace():
    assert text_hash("a\nb\n") == text_hash("a  \r\nb\t\r\n\r\n") == text_hash("a\rb")
    assert text_hash("a\nb") != text_hash("a\n b")
    assert text_hash("a\nb") != text_hash("a\n\nb")


@pytest.mark.parametrize("kind", [SourceKind.MARKDOWN, SourceKind.CODE, SourceKind.TEXT])
def test_chunk_hashes_ignore_line_endings_and_trailing_whitespace(kind):
    text = MARKDOWN + CODE + "word " * 200
    noisy = text.replace("\n", "   \r\n")
    original = chunk_file(load(text, kind), settings(80, 20))
    changed = chunk_file(load(noisy, kind), settings(80, 20))

    assert [c.text_hash for c in changed] == [c.text_hash for c in original]
    assert_consistent(load(noisy, kind), changed, 80)
