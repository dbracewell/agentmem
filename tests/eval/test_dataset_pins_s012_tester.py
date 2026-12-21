"""S-012 tester: cover all variants and subsets for check-before-replace pin enforcement."""

import hashlib
from pathlib import Path

import httpx
import pytest

from agentmem.eval.datasets import graphrag_bench, longmemeval
from agentmem.eval.datasets._common import DatasetError

KEEP_PINS = True  # see tests/eval/conftest.py

_BODY = b'[{"tester": true}]'
_GOOD = hashlib.sha256(_BODY).hexdigest()


def _transport(body: bytes = _BODY) -> httpx.MockTransport:
    return httpx.MockTransport(lambda request: httpx.Response(200, content=body))


def _files(directory: Path) -> list[Path]:
    return [path for path in directory.rglob("*") if path.is_file()]


@pytest.mark.parametrize("variant", ["oracle", "s", "m"])
def test_longmemeval_all_variants_wrong_digest_writes_no_target(
    variant: str, tmp_path: Path
) -> None:
    target = tmp_path / "eval" / "data" / "longmemeval" / longmemeval._FILES[variant]
    with pytest.raises(DatasetError, match="SHA-256"):
        longmemeval.download(variant, base_dir=tmp_path, transport=_transport())
    assert not target.exists()
    assert _files(tmp_path) == []


@pytest.mark.parametrize("variant", ["oracle", "s", "m"])
def test_longmemeval_all_variants_right_digest_replaces_existing_target(
    variant: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(longmemeval.SHA256, variant, _GOOD)
    target = tmp_path / "eval" / "data" / "longmemeval" / longmemeval._FILES[variant]
    target.parent.mkdir(parents=True)
    target.write_bytes(b"old")
    assert longmemeval.download(variant, base_dir=tmp_path, transport=_transport()) == target
    assert target.read_bytes() == _BODY
    assert _files(tmp_path) == [target]


@pytest.mark.parametrize("subset", ["medical", "novel"])
def test_graphrag_both_subsets_wrong_digest_keeps_existing_files(
    subset: str, tmp_path: Path
) -> None:
    folder = tmp_path / "eval" / "data" / "graphrag_bench"
    corpus = folder / "Corpus" / f"{subset}.json"
    questions = folder / "Questions" / f"{subset}_questions.json"
    for path in (corpus, questions):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"old")

    client = httpx.Client(transport=_transport())
    with pytest.raises(DatasetError, match="SHA-256"):
        graphrag_bench.download(tmp_path, [subset], client=client)

    assert corpus.read_bytes() == b"old"
    assert questions.read_bytes() == b"old"
    assert sorted(_files(folder)) == sorted([corpus, questions])


@pytest.mark.parametrize("subset", ["medical", "novel"])
def test_graphrag_questions_wrong_digest_leaves_no_partial_file(
    subset: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(graphrag_bench.SHA256, f"Corpus/{subset}.json", _GOOD)
    folder = tmp_path / "eval" / "data" / "graphrag_bench"
    corpus = folder / "Corpus" / f"{subset}.json"
    questions = folder / "Questions" / f"{subset}_questions.json"
    questions.parent.mkdir(parents=True, exist_ok=True)
    questions.write_bytes(b"old")

    client = httpx.Client(transport=_transport())
    with pytest.raises(DatasetError, match="SHA-256"):
        graphrag_bench.download(tmp_path, [subset], client=client)

    assert corpus.read_bytes() == _BODY
    assert questions.read_bytes() == b"old"
    assert list(folder.rglob("*.part")) == []


@pytest.mark.parametrize("subset", ["medical", "novel"])
def test_graphrag_both_subsets_right_digest_replaces_existing_files(
    subset: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(graphrag_bench.SHA256, f"Corpus/{subset}.json", _GOOD)
    monkeypatch.setitem(graphrag_bench.SHA256, f"Questions/{subset}_questions.json", _GOOD)
    folder = tmp_path / "eval" / "data" / "graphrag_bench"
    corpus = folder / "Corpus" / f"{subset}.json"
    questions = folder / "Questions" / f"{subset}_questions.json"
    for path in (corpus, questions):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"old")

    client = httpx.Client(transport=_transport())
    target = graphrag_bench.download(tmp_path, [subset], client=client)

    assert target == folder
    assert corpus.read_bytes() == _BODY
    assert questions.read_bytes() == _BODY
    assert sorted(_files(folder)) == sorted([corpus, questions])
