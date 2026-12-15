"""Hardened dataset downloads: path checks, HTTPS-only redirects, hashes, clean errors."""

import hashlib
from pathlib import Path

import httpx
import pytest

from agentmem.eval.datasets import _common, graphrag_bench
from agentmem.eval.datasets import errors as dataset_errors
from agentmem.eval.datasets._common import DatasetError
from agentmem.eval.datasets.errors import DatasetError as BenchError

BODY = b'[{"a": 1}]'


def _serve(body: bytes = BODY):
    return httpx.MockTransport(lambda request: httpx.Response(200, content=body))


def _fetch(tmp_path: Path, relative: Path | str = "x.json", **kwargs):
    return _common.download_file(
        "https://example.invalid/x.json",
        Path(relative),
        base_dir=tmp_path,
        max_bytes=1000,
        **kwargs,
    )


def _files(directory: Path) -> list[Path]:
    return [p for p in directory.rglob("*") if p.is_file()]


@pytest.mark.parametrize("relative", ["../x", "a/../../x", "/etc/x", ".", ""])
def test_download_file_rejects_escaping_paths(relative, tmp_path):
    with pytest.raises(ValueError, match="not a path below"):
        _fetch(tmp_path, relative, transport=_serve())

    assert _files(tmp_path) == []


def test_download_file_rejects_a_symlink_out_of_the_data_root(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "eval" / "data").mkdir(parents=True)
    (tmp_path / "eval" / "data" / "link").symlink_to(outside, target_is_directory=True)

    with pytest.raises(ValueError):
        _fetch(tmp_path, "link/x.json", transport=_serve())

    assert _files(outside) == []


def test_common_downloader_refuses_a_redirect_to_http(tmp_path):
    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.scheme == "https":
            return httpx.Response(302, headers={"location": "http://cdn.invalid/x.json"})
        raise AssertionError("the http request must not be sent")

    with pytest.raises(DatasetError, match="HTTPS"):
        _fetch(tmp_path, transport=httpx.MockTransport(handle))

    assert _files(tmp_path) == []


def _graphrag_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_graphrag_downloader_refuses_a_redirect_to_http(tmp_path):
    seen: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(302, headers={"location": "http://cdn.invalid/x.json"})

    with pytest.raises(BenchError, match="HTTPS"):
        graphrag_bench.download(tmp_path, ["medical"], client=_graphrag_client(handle))

    assert len(seen) == 1 and seen[0].startswith("https://")
    assert _files(tmp_path) == []


def test_graphrag_downloader_follows_an_https_redirect(tmp_path):
    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.host == "huggingface.co":
            return httpx.Response(302, headers={"location": "https://cdn.invalid/f.json"})
        return httpx.Response(200, content=BODY)

    target = graphrag_bench.download(tmp_path, ["medical"], client=_graphrag_client(handle))

    assert (target / "Corpus" / "medical.json").read_bytes() == BODY


def test_dataset_error_has_no_control_characters_and_is_bounded():
    hostile = "id\x1b[31m\nred\r\n" + "x" * 10_000

    for error in (
        dataset_errors.DatasetError(Path("f.json"), "bad " + hostile, line=3, entry=hostile),
        dataset_errors.DatasetError(Path("a\nb.json"), "reason"),
        DatasetError(f"cannot read {hostile}"),
    ):
        text = str(error)
        assert not any(ord(c) < 32 or 0x7F <= ord(c) <= 0x9F for c in text)
        assert len(text) < 1000


def test_sha256_match_renames_the_download(tmp_path):
    digest = hashlib.sha256(BODY).hexdigest()

    path = _fetch(tmp_path, transport=_serve(), sha256=digest)

    assert path.read_bytes() == BODY
    assert _files(tmp_path) == [path]


def test_sha256_mismatch_removes_the_partial_file(tmp_path):
    with pytest.raises(DatasetError, match="SHA-256"):
        _fetch(tmp_path, transport=_serve(), sha256="0" * 64)

    assert _files(tmp_path) == []


def test_sha256_mismatch_keeps_the_old_file(tmp_path):
    old = tmp_path / "eval" / "data" / "x.json"
    old.parent.mkdir(parents=True)
    old.write_text("old")

    with pytest.raises(DatasetError, match="SHA-256"):
        _fetch(tmp_path, transport=_serve(), sha256="0" * 64)

    assert _files(tmp_path) == [old]
    assert old.read_text() == "old"


def test_graphrag_sha256_mismatch_and_match(tmp_path, monkeypatch):
    client = _graphrag_client(lambda request: httpx.Response(200, content=BODY))
    monkeypatch.setattr(graphrag_bench, "SHA256", {"Corpus/medical.json": "0" * 64})

    with pytest.raises(BenchError, match="SHA-256"):
        graphrag_bench.download(tmp_path, ["medical"], client=client)
    assert not [p for p in _files(tmp_path) if p.suffix == ".part"]
    assert not (tmp_path / "eval/data/graphrag_bench/Corpus/medical.json").exists()

    digest = hashlib.sha256(BODY).hexdigest()
    monkeypatch.setattr(
        graphrag_bench,
        "SHA256",
        {"Corpus/medical.json": digest, "Questions/medical_questions.json": digest},
    )
    target = graphrag_bench.download(tmp_path, ["medical"], client=client)
    assert (target / "Corpus" / "medical.json").read_bytes() == BODY


def test_connection_error_is_a_dataset_error_with_a_hint(tmp_path):
    def handle(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom\x1b[0m")

    with pytest.raises(DatasetError, match="network") as caught:
        _fetch(tmp_path, transport=httpx.MockTransport(handle))
    assert "\x1b" not in str(caught.value)

    with pytest.raises(BenchError, match="network"):
        graphrag_bench.download(tmp_path, ["medical"], client=_graphrag_client(handle))


@pytest.mark.parametrize("status", [204, 404, 500])
def test_non_200_is_a_dataset_error(status, tmp_path):
    transport = httpx.MockTransport(lambda request: httpx.Response(status))

    with pytest.raises(DatasetError, match=str(status)):
        _fetch(tmp_path, transport=transport)
    with pytest.raises(BenchError, match=str(status)):
        graphrag_bench.download(
            tmp_path, ["medical"], client=_graphrag_client(lambda request: httpx.Response(status))
        )

    assert _files(tmp_path) == []
