"""Hardened dataset downloads: path checks, HTTPS-only redirects, hashes, clean errors."""

import hashlib
import json
from pathlib import Path

import httpx
import pytest

from agentmem.eval.datasets import _common, drift, graphrag_bench, locomo, longmemeval
from agentmem.eval.datasets import errors as dataset_errors
from agentmem.eval.datasets._common import DatasetError
from agentmem.eval.datasets.errors import DatasetError as BenchError

UNPINNED_DOWNLOADS = True  # mocked downloads serve synthetic bodies; see tests/eval/conftest.py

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


def test_download_file_rejects_absolute_path_inside_root_and_parent_to_root(tmp_path):
    inside_abs = tmp_path / "eval" / "data" / "x.json"

    for bad in (inside_abs, Path("sub/..")):
        with pytest.raises(ValueError, match="not a path below"):
            _fetch(tmp_path, bad, transport=_serve())

    assert _files(tmp_path) == []


def test_multi_hop_redirect_to_http_is_refused_by_both_downloaders(tmp_path):
    common_seen: list[str] = []

    def common_handle(request: httpx.Request) -> httpx.Response:
        common_seen.append(str(request.url))
        if request.url.host == "example.invalid":
            return httpx.Response(302, headers={"location": "https://hop.invalid/x.json"})
        if request.url.host == "hop.invalid":
            return httpx.Response(307, headers={"location": "http://downgrade.invalid/x.json"})
        raise AssertionError("the http request must not be sent")

    with pytest.raises(DatasetError, match="HTTPS"):
        _fetch(tmp_path, transport=httpx.MockTransport(common_handle))
    assert len(common_seen) == 2
    assert all(url.startswith("https://") for url in common_seen)

    bench_seen: list[str] = []

    def bench_handle(request: httpx.Request) -> httpx.Response:
        bench_seen.append(str(request.url))
        if request.url.host == "huggingface.co":
            return httpx.Response(301, headers={"location": "https://hop.invalid/f.json"})
        if request.url.host == "hop.invalid":
            return httpx.Response(302, headers={"location": "http://downgrade.invalid/f.json"})
        raise AssertionError("the http request must not be sent")

    # Even a caller-supplied client with follow_redirects=True must not follow an http downgrade.
    client = httpx.Client(transport=httpx.MockTransport(bench_handle), follow_redirects=True)
    with pytest.raises(BenchError, match="HTTPS"):
        graphrag_bench.download(tmp_path, ["medical"], client=client)
    assert len(bench_seen) == 2
    assert all(url.startswith("https://") for url in bench_seen)
    assert _files(tmp_path) == []


def test_graphrag_downloader_rejects_redirect_loops_and_empty_location(tmp_path):
    loop = _graphrag_client(
        lambda request: httpx.Response(302, headers={"location": "https://cdn.invalid/loop"})
    )
    with pytest.raises(BenchError, match="too many redirects"):
        graphrag_bench.download(tmp_path, ["medical"], client=loop)

    empty_loc = _graphrag_client(lambda request: httpx.Response(302, headers={"location": ""}))
    with pytest.raises(BenchError, match="redirect without a location"):
        graphrag_bench.download(tmp_path, ["medical"], client=empty_loc)

    assert _files(tmp_path) == []


def _assert_clean_and_bounded(text: str) -> None:
    assert not any(ord(c) < 32 or 0x7F <= ord(c) <= 0x9F for c in text)
    assert len(text) < 1000


def test_drift_and_graphrag_loaders_sanitize_hostile_ids_in_dataset_errors(tmp_path):
    hostile = "id\x1b[31m\x9b32m\nred\r\n" + "x" * 10_000
    questions = [
        {
            "id": "q1",
            "at": "2025-02-01T00:00:00Z",
            "question": "What?",
            "answer": "one",
            "query_type": "factual",
            "tests_update": False,
        }
    ]

    # Drift duplicate id (entry) and same-time conflict (reason + entry).
    dup_dir = tmp_path / "drift_dup"
    dup_dir.mkdir()
    base_version = {"id": hostile, "source": "a.md", "at": "2025-01-01T00:00:00Z", "text": "one"}
    (dup_dir / "sources.jsonl").write_text(
        "\n".join(json.dumps(r) for r in (base_version, base_version)) + "\n", encoding="utf-8"
    )
    (dup_dir / "questions.jsonl").write_text(json.dumps(questions[0]) + "\n", encoding="utf-8")
    with pytest.raises(BenchError) as dup_caught:
        list(drift.load(dup_dir))
    _assert_clean_and_bounded(str(dup_caught.value))
    assert dup_caught.value.entry is not None
    _assert_clean_and_bounded(dup_caught.value.entry)

    same_time_dir = tmp_path / "drift_same_time"
    same_time_dir.mkdir()
    second_version = base_version | {"id": "other\x1b[0m\n" + "y" * 5000}
    (same_time_dir / "sources.jsonl").write_text(
        "\n".join(json.dumps(r) for r in (base_version, second_version)) + "\n", encoding="utf-8"
    )
    (same_time_dir / "questions.jsonl").write_text(
        json.dumps(questions[0]) + "\n", encoding="utf-8"
    )
    with pytest.raises(BenchError) as same_caught:
        list(drift.load(same_time_dir))
    _assert_clean_and_bounded(str(same_caught.value))

    # GraphRAG-Bench loader with hostile id in Questions.
    gb_dir = tmp_path / "gb"
    (gb_dir / "Corpus").mkdir(parents=True)
    (gb_dir / "Questions").mkdir(parents=True)
    (gb_dir / "Corpus" / "medical.json").write_text(
        json.dumps({"corpus_name": "Medical", "context": "ctx"}), encoding="utf-8"
    )
    (gb_dir / "Questions" / "medical_questions.json").write_text(
        json.dumps(
            [
                {
                    "id": hostile,
                    "source": "Missing\x1b[31m\n" + "z" * 5000,
                    "question": "Q?",
                    "answer": "A",
                    "question_type": "Fact Retrieval",
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(BenchError) as gb_caught:
        list(graphrag_bench.load(gb_dir))
    _assert_clean_and_bounded(str(gb_caught.value))


def test_locomo_and_longmemeval_sha256_pins_and_uppercase_match(tmp_path, monkeypatch):
    # This module opts out of the real pins (conftest); each case below sets its own.
    digest = hashlib.sha256(BODY).hexdigest().upper()

    monkeypatch.setattr(locomo, "SHA256", "0" * 64)
    with pytest.raises(DatasetError, match="SHA-256"):
        locomo.download(base_dir=tmp_path, transport=_serve())
    assert _files(tmp_path) == []

    monkeypatch.setattr(locomo, "SHA256", digest)
    locomo_path = locomo.download(base_dir=tmp_path, transport=_serve())
    assert locomo_path.read_bytes() == BODY

    monkeypatch.setattr(longmemeval, "SHA256", {"s": "0" * 64})
    with pytest.raises(DatasetError, match="SHA-256"):
        longmemeval.download("s", base_dir=tmp_path, transport=_serve())
    assert not [p for p in _files(tmp_path) if p.suffix == ".part"]

    monkeypatch.setattr(longmemeval, "SHA256", {"s": digest})
    lme_path = longmemeval.download("s", base_dir=tmp_path, transport=_serve())
    assert lme_path.read_bytes() == BODY


def test_timeout_and_midstream_read_error_produce_clean_dataset_error_without_partials(tmp_path):
    class _BrokenStream(httpx.SyncByteStream):
        def __iter__(self):
            yield b"partial"
            raise httpx.ReadError("reset\x1b[31m\nline2")

    def broken(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_BrokenStream())

    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out\x1b[0m\nnext")

    for handler in (broken, timeout):
        with pytest.raises(DatasetError, match="network") as common_err:
            _fetch(tmp_path, transport=httpx.MockTransport(handler))
        _assert_clean_and_bounded(str(common_err.value))

        with pytest.raises(BenchError, match="network") as bench_err:
            graphrag_bench.download(tmp_path, ["medical"], client=_graphrag_client(handler))
        _assert_clean_and_bounded(str(bench_err.value))

    assert _files(tmp_path) == []


def test_download_file_rejects_dotdot_that_returns_inside_the_root(tmp_path):
    base = tmp_path / "project"
    base.mkdir()

    with pytest.raises(ValueError):
        _common.download_file(
            "https://example.invalid/x.json",
            Path("../../outside/../project/eval/data/x.json"),
            base_dir=base,
            max_bytes=100,
            transport=_serve(),
        )

    assert not (tmp_path / "outside").exists()


def test_graphrag_cross_origin_redirect_drops_credentials(tmp_path):
    seen: dict[str, str | None] = {}

    def handle(request: httpx.Request) -> httpx.Response:
        seen[request.url.host] = request.headers.get("authorization")
        if request.url.host == "huggingface.co":
            return httpx.Response(302, headers={"location": "https://cdn.invalid/f.json"})
        return httpx.Response(200, content=BODY)

    client = httpx.Client(
        transport=httpx.MockTransport(handle), headers={"Authorization": "Bearer secret"}
    )
    graphrag_bench.download(tmp_path, ["medical"], client=client)

    assert seen["huggingface.co"] == "Bearer secret"
    assert seen["cdn.invalid"] is None


def test_graphrag_two_hop_foreign_redirect_and_client_auth_drop_credentials(tmp_path):
    seen: list[tuple[str, str, str | None, str | None]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(
            (
                request.url.host,
                request.url.path,
                request.headers.get("authorization"),
                request.headers.get("cookie"),
            )
        )
        if request.url.host == "huggingface.co":
            return httpx.Response(302, headers={"location": "https://cdn.invalid/step1"})
        if request.url.path == "/step1":
            return httpx.Response(302, headers={"location": "/step2"})
        return httpx.Response(200, content=BODY)

    client = httpx.Client(
        transport=httpx.MockTransport(handle),
        headers={"Authorization": "Bearer secret"},
        cookies={"session": "s"},
        auth=httpx.BasicAuth("user", "pass"),
    )
    graphrag_bench.download(tmp_path, ["medical"], client=client)

    first = seen[0]
    assert first[0] == "huggingface.co" and first[2] is not None
    foreign = [entry for entry in seen if entry[0] == "cdn.invalid"]
    assert {entry[1] for entry in foreign} >= {"/step1", "/step2"}
    assert all(entry[2] is None and entry[3] is None for entry in foreign)


def test_common_malformed_url_is_a_dataset_error(tmp_path):
    with pytest.raises(DatasetError, match="cannot download"):
        _common.download_file(
            "https://example.invalid:notaport/x",
            Path("x.json"),
            base_dir=tmp_path,
            max_bytes=100,
            transport=_serve(),
        )


def test_graphrag_malformed_location_is_a_dataset_error(tmp_path):
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "https://exa mple:99999999/x"})

    with pytest.raises(BenchError, match="download failed"):
        graphrag_bench.download(tmp_path, ["medical"], client=_graphrag_client(handle))


def test_unicode_line_separators_are_removed():
    text = "a" + chr(0x2028) + "b" + chr(0x2029) + "c"

    assert chr(0x2028) not in str(dataset_errors.DatasetError(Path("f"), text))
