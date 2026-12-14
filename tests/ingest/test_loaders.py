import io
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pypdf import PdfReader, PdfWriter

from agentmem.config import IngestSettings
from agentmem.ingest.loaders import DEFAULT_MAX_BYTES, LoadError, detect_kind, load_file
from agentmem.models import LoadedFile, SourceKind

FIXTURES = Path(__file__).parents[1] / "fixtures" / "loaders"


def write(tmp_path: Path, name: str, data: bytes) -> Path:
    path = tmp_path / name
    path.write_bytes(data)
    return path


def skipped(path: Path, **kwargs) -> str:
    with pytest.raises(LoadError) as error:
        load_file(path, **kwargs)
    assert error.value.path == path
    assert str(path) in str(error.value)
    return error.value.reason


@pytest.mark.parametrize(
    ("name", "kind", "expected"),
    [
        ("sample.md", SourceKind.MARKDOWN, "Ada leads the Atlas project."),
        ("sample.py", SourceKind.CODE, "def greet(name: str) -> str:"),
        ("sample.txt", SourceKind.TEXT, "Atlas release"),
    ],
)
def test_text_fixtures_load(name, kind, expected):
    loaded = load_file(FIXTURES / name)

    assert loaded.kind is kind
    assert loaded.path == FIXTURES / name
    assert loaded.text == (FIXTURES / name).read_text(encoding="utf-8")
    assert expected in loaded.text
    assert loaded.pages == []
    assert loaded.metadata["decode_errors"] is False


def test_pdf_keeps_page_numbers_and_boundaries():
    path = FIXTURES / "sample.pdf"
    PdfReader(path, strict=True).pages[1].extract_text()

    loaded = load_file(path)

    assert loaded.kind is SourceKind.PDF
    assert [span.page for span in loaded.pages] == [1, 2]
    texts = [loaded.text[span.start_offset : span.end_offset] for span in loaded.pages]
    assert texts == ["Alpha page one", "Beta page two"]


def test_blank_pdf_page_keeps_later_page_numbers(tmp_path):
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.append(PdfReader(FIXTURES / "sample.pdf"))
    buffer = io.BytesIO()
    writer.write(buffer)

    loaded = load_file(write(tmp_path, "blank.pdf", buffer.getvalue()))

    assert [span.page for span in loaded.pages] == [1, 2, 3]
    second = loaded.pages[1]
    assert loaded.pages[0].start_offset == loaded.pages[0].end_offset == 0
    assert loaded.text[second.start_offset : second.end_offset] == "Alpha page one"


def test_password_protected_pdf_is_skipped(tmp_path):
    writer = PdfWriter(clone_from=FIXTURES / "sample.pdf")
    writer.encrypt("secret", algorithm="RC4-128")
    buffer = io.BytesIO()
    writer.write(buffer)

    assert "password" in skipped(write(tmp_path, "locked.pdf", buffer.getvalue()))


@pytest.mark.parametrize(
    "data",
    [b"", b"not a pdf at all", b"%PDF-1.4\ngarbage", b"\x00\x01\x02" * 100],
)
def test_corrupt_pdf_is_skipped(tmp_path, data):
    assert "corrupt" in skipped(write(tmp_path, "bad.pdf", data))


def test_pdf_text_over_the_limit_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr("pypdf.PageObject.extract_text", lambda self: "x" * 2000)

    assert "larger than the limit" in skipped(FIXTURES / "sample.pdf", max_bytes=1500)


@pytest.mark.parametrize("data", [b"abc\x00def", b"\x01\x02\x03\x04text"])
def test_binary_content_is_skipped(tmp_path, data):
    assert skipped(write(tmp_path, "blob.txt", data)) == "binary content"


@pytest.mark.parametrize("name", ["image.png", "archive.zip", ".env", "noextension"])
def test_unsupported_types_are_skipped(tmp_path, name):
    assert "unsupported" in skipped(write(tmp_path, name, b"data"))


def test_size_limit(tmp_path):
    path = write(tmp_path, "big.md", b"x" * 11)

    assert "larger than the limit" in skipped(path, max_bytes=10)
    assert load_file(path, max_bytes=11).text == "x" * 11


def test_default_size_limit_matches_the_settings():
    assert DEFAULT_MAX_BYTES == IngestSettings().max_file_bytes


def test_missing_file_and_directory_are_skipped(tmp_path):
    (tmp_path / "folder.md").mkdir()

    assert "cannot read" in skipped(tmp_path / "missing.md")
    skipped(tmp_path / "folder.md")


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_named_pipe_is_skipped_without_blocking(tmp_path):
    os.mkfifo(tmp_path / "pipe.txt")

    assert skipped(tmp_path / "pipe.txt") == "not a regular file"


def test_undecodable_bytes_are_replaced(tmp_path):
    loaded = load_file(write(tmp_path, "latin1.txt", b"caf\xe9 au lait"))

    assert loaded.text == "caf� au lait"
    assert loaded.metadata["decode_errors"] is True


@pytest.mark.parametrize(
    "data",
    ["héllo\r\nworld\r".encode("utf-8-sig"), "héllo\r\nworld\r".encode("utf-16")],
)
def test_byte_order_marks_and_line_endings(tmp_path, data):
    assert load_file(write(tmp_path, "bom.md", data)).text == "héllo\nworld\n"


def test_empty_file_loads(tmp_path):
    assert load_file(write(tmp_path, "empty.md", b"")).text == ""


def test_mtime_is_utc(tmp_path):
    path = write(tmp_path, "note.md", b"hi")
    os.utime(path, (1_700_000_000, 1_700_000_000))

    assert load_file(str(path)).mtime == datetime.fromtimestamp(1_700_000_000, UTC)


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("A.MD", SourceKind.MARKDOWN),
        ("a.Pdf", SourceKind.PDF),
        ("main.rs", SourceKind.CODE),
        ("Makefile", SourceKind.CODE),
        ("LICENSE", SourceKind.TEXT),
        ("a.exe", None),
    ],
)
def test_detect_kind(name, kind):
    assert detect_kind(Path(name)) is kind


@pytest.mark.parametrize("name", ["sample.md", "sample.pdf", "sample.py", "sample.txt"])
def test_fixtures_return_loaded_file_with_size_metadata(name):
    path = FIXTURES / name

    loaded = load_file(path)

    assert isinstance(loaded, LoadedFile)
    assert loaded.metadata["size_bytes"] == path.stat().st_size


def test_zero_page_pdf_is_skipped(tmp_path):
    buffer = io.BytesIO()
    PdfWriter().write(buffer)

    assert "no pages" in skipped(write(tmp_path, "empty_pages.pdf", buffer.getvalue()))


def test_oversize_pdf_file_is_skipped():
    path = FIXTURES / "sample.pdf"

    assert "larger than the limit" in skipped(path, max_bytes=path.stat().st_size - 1)


def test_pdf_cleans_nuls_surrogates_and_line_endings(monkeypatch):
    pages = iter(["first\x00\r\nline", "second\ud800\rline"])
    monkeypatch.setattr("pypdf.PageObject.extract_text", lambda self: next(pages))

    loaded = load_file(FIXTURES / "sample.pdf")

    assert "\x00" not in loaded.text
    assert "\r" not in loaded.text
    loaded.text.encode("utf-8")
    texts = [loaded.text[span.start_offset : span.end_offset] for span in loaded.pages]
    assert texts == ["first\nline", "second?\nline"]


def test_utf16_with_nul_is_skipped_as_binary(tmp_path):
    path = write(tmp_path, "utf32.txt", b"\xff\xfe\x00\x00a\x00\x00\x00")

    assert skipped(path) == "binary content"


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("bad.md", b"# title\n\x80\xff"),
        ("bad.py", b"# comment \xfe\xff\n"),
        ("bom_utf8.txt", b"\xef\xbb\xbfcaf\xe9"),
        ("odd_utf16.txt", b"\xff\xfeabc"),
        ("surrogate_utf16.txt", b"\xff\xfe\x00\xd8"),
    ],
)
def test_undecodable_bytes_never_raise(tmp_path, name, data):
    loaded = load_file(write(tmp_path, name, data))

    assert "\ufffd" in loaded.text
    assert loaded.metadata["decode_errors"] is True
    loaded.text.encode("utf-8")


def test_broken_symlink_is_skipped(tmp_path):
    link = tmp_path / "broken.md"
    link.symlink_to(tmp_path / "does_not_exist.md")

    assert "cannot read" in skipped(link)
