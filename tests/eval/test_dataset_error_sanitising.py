"""S-053 tester: independent verification of criterion 3 (clean, bounded DatasetError messages).

These tests complement ``test_dataset_downloads.py`` by asserting the two ``DatasetError``
classes (``errors.DatasetError`` and ``_common.DatasetError``) strip every C0/C1 control
character plus U+2028/U+2029, and stay length-bounded, for hostile untrusted ids.
"""

import hashlib
from pathlib import Path

import httpx
import pytest

from agentmem.eval.datasets import _common
from agentmem.eval.datasets import errors as dataset_errors
from agentmem.eval.datasets._common import DatasetError as CommonError

_CONTROL_AND_SEPARATORS = [
    "\x00",
    "\x1b",  # ANSI escape introducer
    "\x07",
    "\n",
    "\r",
    "\x0b",
    "\x0c",
    "\x1f",
    "\x7f",
    "\x85",
    "\x9b",
    "\u2028",  # LINE SEPARATOR
    "\u2029",  # PARAGRAPH SEPARATOR
]


def _assert_clean(text: str) -> None:
    for bad in _CONTROL_AND_SEPARATORS:
        assert bad not in text, f"{bad!r} survived in {text!r}"
    # No residual C0 or C1 control characters.
    assert not any(ord(c) < 32 or 0x7F <= ord(c) <= 0x9F for c in text)


def test_unicode_line_separators_are_removed_from_both_kinds():
    hostile = "a\u2028b\u2029c"

    bench = str(dataset_errors.DatasetError(Path("f"), hostile))
    common = str(CommonError(hostile))

    for text in (bench, common):
        assert "\u2028" not in text
        assert "\u2029" not in text


def test_bench_dataset_error_strips_every_control_char_and_is_bounded():
    hostile = "".join(_CONTROL_AND_SEPARATORS) * 50 + "id"

    err = dataset_errors.DatasetError(
        Path("a\u2028b.json"), "bad " + hostile, line=3, entry=hostile
    )
    _assert_clean(str(err))
    assert len(str(err)) < 1000
    _assert_clean(err.reason)
    assert err.entry is not None
    _assert_clean(err.entry)


def test_common_dataset_error_strips_every_control_char_and_is_bounded():
    hostile = "".join(_CONTROL_AND_SEPARATORS) * 100

    _assert_clean(str(CommonError(f"cannot download {hostile}")))
    assert len(str(CommonError("z" * 10_000))) <= 600


def test_describe_output_is_clean_and_bounded():
    class Boom(Exception):
        pass

    text = _common.describe(Boom("x" + "\x1b[31m\n" + "y" * 5000))
    _assert_clean(text)
    assert len(text) <= 200


def test_download_file_message_never_leaks_control_chars_on_non_200(tmp_path):
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, headers={"x-server": "evil\x1b[0m\nboom"})

    with pytest.raises(CommonError) as caught:
        _common.download_file(
            "https://example.invalid/x.json",
            Path("x.json"),
            base_dir=tmp_path,
            max_bytes=1000,
            transport=httpx.MockTransport(handle),
        )
    _assert_clean(str(caught.value))


def test_sha256_uppercase_pin_matches_and_lowercase_mismatch_is_caught(tmp_path):
    body = b"payload"
    digest = hashlib.sha256(body).hexdigest()
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=body))

    path = _common.download_file(
        "https://example.invalid/x.json",
        Path("x.json"),
        base_dir=tmp_path,
        max_bytes=1000,
        transport=transport,
        sha256=digest.upper(),
    )
    assert path.read_bytes() == body

    with pytest.raises(CommonError, match="SHA-256"):
        _common.download_file(
            "https://example.invalid/y.json",
            Path("y.json"),
            base_dir=tmp_path,
            max_bytes=1000,
            transport=transport,
            sha256="0" * 64,
        )
    leftovers = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert not any(p.suffix == ".part" for p in leftovers)
