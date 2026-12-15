"""S-062 tester: every loader and downloader error is caught by the single DatasetError.

The engineer's test covers the identity of the three names and locomo/longmemeval; this covers
the remaining raise sites (``_common.read_records``, ``_common.download_file``, ``drift``,
``graphrag_bench``), catching only through ``agentmem.eval.datasets.DatasetError``.
"""

import json
from pathlib import Path

import httpx
import pytest

import agentmem.eval.datasets as datasets
from agentmem.eval.datasets import _common, drift, graphrag_bench, locomo, longmemeval


def test_catching_via_any_name_catches_errors_from_every_module():
    """All three import paths name one class, so one except clause is enough everywhere."""
    import agentmem.eval.datasets._common as common_mod
    import agentmem.eval.datasets.errors as errors_mod

    caught_by = 0
    for module in (locomo, longmemeval, drift, graphrag_bench):
        with pytest.raises(common_mod.DatasetError):
            list(module.load(Path("definitely-missing")))
        caught_by += 1
    with pytest.raises(errors_mod.DatasetError):
        _common.read_records(Path("definitely-missing.json"), "download it")
    caught_by += 1
    assert caught_by == 5


def test_read_records_missing_file_message_is_sanitised_and_bounded():
    path = Path("bad\nfile\x1b")
    hostile = "x" * 1000
    with pytest.raises(datasets.DatasetError) as caught:
        _common.read_records(path, hostile)
    message = str(caught.value)
    assert "\n" not in message and "\x1b" not in message
    assert len(message) <= 600


def test_download_file_errors_are_the_single_type(tmp_path: Path):
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    with pytest.raises(datasets.DatasetError, match="HTTP status 500"):
        _common.download_file(
            "https://example.invalid/x.json",
            Path("x.json"),
            base_dir=tmp_path,
            max_bytes=1000,
            transport=httpx.MockTransport(handle),
        )
    with pytest.raises(datasets.DatasetError, match="HTTPS"):
        _common.download_file(
            "http://example.invalid/x.json",
            Path("x.json"),
            base_dir=tmp_path,
            max_bytes=1000,
            transport=httpx.MockTransport(handle),
        )


def test_drift_bad_line_is_the_single_type(tmp_path: Path):
    source = {"id": "v1", "source": "a.md", "at": "2025-01-01T00:00:00Z", "text": "one"}
    (tmp_path / "sources.jsonl").write_text(json.dumps(source) + "\n", encoding="utf-8")
    (tmp_path / "questions.jsonl").write_text("not json\n", encoding="utf-8")
    with pytest.raises(datasets.DatasetError, match=r"questions\.jsonl:1: invalid JSON"):
        list(drift.load(tmp_path))


def test_graphrag_bench_missing_questions_is_the_single_type(tmp_path: Path):
    with pytest.raises(datasets.DatasetError, match="no Questions"):
        list(graphrag_bench.load(tmp_path))


def test_both_constructor_forms_are_the_single_type():
    located = datasets.DatasetError(Path("f.json"), "bad record", line=1)
    plain = datasets.DatasetError("a ready-made message")
    for error in (located, plain):
        assert type(error) is datasets.DatasetError
        assert isinstance(error, _common.DatasetError)
