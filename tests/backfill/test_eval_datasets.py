import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from agentmem.eval.datasets import _common
from agentmem.eval.datasets._common import (
    DatasetError,
    check_limit,
    describe,
    download_file,
    parse_time,
    read_records,
)
from agentmem.eval.datasets.drift import load as load_drift

DRIFT_DIR = Path(__file__).parents[2] / "eval" / "corpora" / "drift"


def test_read_records_returns_the_json_list(tmp_path):
    path = tmp_path / "d.json"
    path.write_text(json.dumps([{"a": 1}]))
    assert read_records(path, "download it") == [{"a": 1}]


@pytest.mark.parametrize("content", [None, "{not json", '{"a": 1}'])
def test_read_records_errors_say_how_to_download(tmp_path, content):
    path = tmp_path / "d.json"
    if content is not None:
        path.write_text(content)
    with pytest.raises(DatasetError, match="download it"):
        read_records(path, "download it")


def test_check_limit_and_parse_time():
    check_limit(None)
    check_limit(0)
    with pytest.raises(ValueError, match="limit"):
        check_limit(-1)
    assert parse_time("2024-03-05", "%Y-%m-%d") == datetime(2024, 3, 5, tzinfo=UTC)


def test_describe_is_one_line_and_bounded():
    text = describe(ValueError("a\nb\x00" + "x" * 5000))
    assert "\n" not in text
    assert text.startswith("ValueError: a b")
    assert len(text) < 1000


def test_download_file_writes_the_body(tmp_path):
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=b"hello"))
    target = download_file(
        "https://example.test/f",
        _rel("f.json"),
        base_dir=tmp_path,
        max_bytes=100,
        transport=transport,
    )
    assert target.read_bytes() == b"hello"
    assert not list(target.parent.glob("*.part"))


def test_download_file_enforces_size_https_and_status(tmp_path):
    ok = httpx.MockTransport(lambda request: httpx.Response(200, content=b"x" * 50))
    with pytest.raises(DatasetError, match="larger than"):
        download_file("https://e.test/f", _rel("f"), base_dir=tmp_path, max_bytes=10, transport=ok)
    with pytest.raises(DatasetError, match="HTTPS"):
        download_file("http://e.test/f", _rel("f"), base_dir=tmp_path, max_bytes=10, transport=ok)
    missing = httpx.MockTransport(lambda request: httpx.Response(404))
    with pytest.raises(DatasetError, match="cannot download"):
        download_file(
            "https://e.test/f", _rel("f"), base_dir=tmp_path, max_bytes=10, transport=missing
        )
    assert not (tmp_path / _common.DATA_DIR / "f").exists()


def test_the_shipped_drift_corpus_loads():
    items = list(load_drift(DRIFT_DIR))
    assert items
    assert all(item.question and item.gold_answer for item in items)


def _rel(name):
    return Path(name)
