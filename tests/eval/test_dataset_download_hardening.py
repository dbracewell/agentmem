"""S-053 tester: independent checks for download hardening edge cases.

Complements ``test_dataset_downloads.py``: a plain http URL handed to the common downloader
directly, a redirect loop there, and the cross-origin latch in the GraphRAG-Bench downloader
staying down even when a redirect returns to the first host.
"""

import hashlib
from pathlib import Path

import httpx
import pytest

from agentmem.eval.datasets import _common, graphrag_bench
from agentmem.eval.datasets._common import DatasetError

BODY = b'[{"a": 1}]'


def _files(directory: Path) -> list[Path]:
    return [p for p in directory.rglob("*") if p.is_file()]


def test_common_downloader_refuses_a_plain_http_url(tmp_path):
    def handle(request: httpx.Request) -> httpx.Response:
        raise AssertionError("the http request must not be sent")

    with pytest.raises(DatasetError, match="HTTPS"):
        _common.download_file(
            "http://example.invalid/x.json",
            Path("x.json"),
            base_dir=tmp_path,
            max_bytes=1000,
            transport=httpx.MockTransport(handle),
        )
    assert _files(tmp_path) == []


def test_common_downloader_redirect_loop_is_a_clean_dataset_error(tmp_path):
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": str(request.url)})

    with pytest.raises(DatasetError, match="network") as caught:
        _common.download_file(
            "https://example.invalid/x.json",
            Path("x.json"),
            base_dir=tmp_path,
            max_bytes=1000,
            transport=httpx.MockTransport(handle),
        )
    text = str(caught.value)
    assert not any(ord(c) < 32 or 0x7F <= ord(c) <= 0x9F for c in text)
    assert len(text) < 1000
    assert _files(tmp_path) == []


def test_graphrag_latch_stays_down_after_returning_to_the_first_host(tmp_path):
    seen: dict[str, str | None] = {}

    def handle(request: httpx.Request) -> httpx.Response:
        key = request.url.host + request.url.path
        seen[key] = request.headers.get("authorization")
        if request.url.path == "/start":
            return httpx.Response(302, headers={"location": "https://cdn.invalid/out"})
        if request.url.path == "/out":
            return httpx.Response(302, headers={"location": "https://huggingface.co/end"})
        return httpx.Response(200, content=BODY)

    client = httpx.Client(
        transport=httpx.MockTransport(handle), headers={"Authorization": "Bearer secret"}
    )
    graphrag_bench._fetch(client, "https://huggingface.co/start", tmp_path / "x.json")

    assert seen["huggingface.co/start"] == "Bearer secret"
    assert seen["cdn.invalid/out"] is None
    # Latched: returning to the first host does not make it trusted again.
    assert seen["huggingface.co/end"] is None


def test_graphrag_download_passes_the_per_file_pin_to_every_file(tmp_path, monkeypatch):
    digest = hashlib.sha256(BODY).hexdigest()
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, content=BODY)

    client = httpx.Client(transport=httpx.MockTransport(handle))
    # A pin keyed by the wrong name is no pin for this file: fail closed before any request.
    monkeypatch.setattr(graphrag_bench, "SHA256", {"Corpus/novel.json": "0" * 64})
    with pytest.raises(DatasetError, match="no SHA-256 pin"):
        graphrag_bench.download(tmp_path, ["medical"], client=client)
    assert requests == []
    assert _files(tmp_path) == []

    # A correct pin for every fetched name succeeds, including uppercase hex.
    monkeypatch.setattr(
        graphrag_bench,
        "SHA256",
        {
            "Corpus/medical.json": digest.upper(),
            "Questions/medical_questions.json": digest.upper(),
        },
    )
    target = graphrag_bench.download(tmp_path, ["medical"], client=client)
    assert (target / "Corpus" / "medical.json").read_bytes() == BODY
    assert not [p for p in _files(tmp_path) if p.suffix == ".part"]
