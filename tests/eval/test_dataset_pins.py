"""SHA-256 pins: well-formed, and enforced by the check-before-replace download path."""

import hashlib
import re
from pathlib import Path

import httpx
import pytest

from agentmem.eval.datasets import graphrag_bench, locomo, longmemeval
from agentmem.eval.datasets._common import DatasetError

KEEP_PINS = True  # see tests/eval/conftest.py

_HEX = re.compile(r"[0-9a-f]{64}")
_BODY = b'[{"hello": "world"}]'
_GOOD = hashlib.sha256(_BODY).hexdigest()


def _transport(body: bytes = _BODY) -> httpx.MockTransport:
    return httpx.MockTransport(lambda request: httpx.Response(200, content=body))


def test_pins_are_well_formed() -> None:
    pins = [locomo.SHA256, *longmemeval.SHA256.values(), *graphrag_bench.SHA256.values()]
    assert set(longmemeval.SHA256) == {"oracle", "s", "m"}
    assert set(graphrag_bench.SHA256) == {
        "Corpus/medical.json",
        "Corpus/novel.json",
        "Questions/medical_questions.json",
        "Questions/novel_questions.json",
    }
    assert len(pins) == 8
    for pin in pins:
        assert pin is not None
        assert _HEX.fullmatch(pin), pin


def test_locomo_wrong_digest_is_rejected(tmp_path: Path) -> None:
    target = tmp_path / "eval" / "data" / "locomo" / "locomo10.json"
    with pytest.raises(DatasetError, match="SHA-256"):
        locomo.download(base_dir=tmp_path, transport=_transport())  # pinned to the real file
    assert not target.exists()
    assert list(target.parent.glob("*.part")) == []


def test_locomo_right_digest_replaces_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(locomo, "SHA256", _GOOD)
    target = tmp_path / "eval" / "data" / "locomo" / "locomo10.json"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"old")
    assert locomo.download(base_dir=tmp_path, transport=_transport()) == target
    assert target.read_bytes() == _BODY
    assert list(target.parent.glob("*.part")) == []


def test_longmemeval_wrong_digest_keeps_old_file(tmp_path: Path) -> None:
    target = tmp_path / "eval" / "data" / "longmemeval" / longmemeval._FILES["oracle"]
    target.parent.mkdir(parents=True)
    target.write_bytes(b"old")
    with pytest.raises(DatasetError):
        longmemeval.download("oracle", base_dir=tmp_path, transport=_transport())
    assert target.read_bytes() == b"old"
    assert list(target.parent.glob("*.part")) == []


def test_longmemeval_right_digest_replaces_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(longmemeval.SHA256, "oracle", _GOOD)
    path = longmemeval.download("oracle", base_dir=tmp_path, transport=_transport())
    assert path.read_bytes() == _BODY


def test_graphrag_wrong_digest_writes_nothing(tmp_path: Path) -> None:
    client = httpx.Client(transport=_transport())
    with pytest.raises(DatasetError, match="SHA-256"):
        graphrag_bench.download(tmp_path, ["medical"], client=client)
    folder = tmp_path / "eval" / "data" / "graphrag_bench"
    assert [p for p in folder.rglob("*") if p.is_file()] == []


def test_graphrag_right_digest_replaces_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in list(graphrag_bench.SHA256):
        monkeypatch.setitem(graphrag_bench.SHA256, name, _GOOD)
    client = httpx.Client(transport=_transport())
    target = graphrag_bench.download(tmp_path, ["medical"], client=client)
    files = sorted(p.name for p in target.rglob("*") if p.is_file())
    assert files == ["medical.json", "medical_questions.json"]
    assert (target / "Corpus" / "medical.json").read_bytes() == _BODY
