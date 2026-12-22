"""S-008 tester: additional edge-case tests for iter_json_array and realdata marker."""

import json
import tomllib
from pathlib import Path

import pytest

from agentmem.eval.datasets._common import DatasetError, iter_json_array, read_records

HOW = "download it again"
REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "text",
    [
        "[0.5]",
        "[-0.5]",
        "[1e5]",
        "[1.5e+2]",
        "[1.5e-2]",
        "[100E+3]",
        "[1e+2, 1e-2, -0, 0.5, 1234567890]",
    ],
)
def test_decimal_and_exponent_numbers_split_across_blocks(tmp_path: Path, text: str) -> None:
    path = tmp_path / "numbers.json"
    path.write_text(text, encoding="utf-8")
    expected = json.loads(text)
    for block in range(1, len(text) + 1):
        assert list(iter_json_array(path, HOW, block_chars=block)) == expected, f"block={block}"


def test_bad_input_offset_across_multiple_blocks(tmp_path: Path) -> None:
    text = '[100, 200, 300, 400, 500, {"k": bad}]'
    path = tmp_path / "bad.json"
    path.write_text(text, encoding="utf-8")
    expected_offset = text.index("bad")
    with pytest.raises(DatasetError) as info:
        list(iter_json_array(path, HOW, block_chars=3))
    assert str(path) in str(info.value)
    assert f"offset {expected_offset}" in str(info.value)


def test_bad_utf8_past_first_chunk_raises_dataset_error_with_path(tmp_path: Path) -> None:
    path = tmp_path / "bad_utf8.json"
    path.write_bytes(b"[" + b"1," * 5000 + b"\xff" + b"]")
    with pytest.raises(DatasetError) as info:
        list(iter_json_array(path, HOW, block_chars=32))
    assert str(path) in str(info.value)


def test_non_positive_block_chars_rejected(tmp_path: Path) -> None:
    path = tmp_path / "ok.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="block_chars"):
        list(iter_json_array(path, HOW, block_chars=0))


def test_read_records_remains_available(tmp_path: Path) -> None:
    path = tmp_path / "ok.json"
    path.write_text("[1, 2, 3]", encoding="utf-8")
    assert read_records(path, HOW) == [1, 2, 3]


def test_realdata_marker_registered_and_not_deselected() -> None:
    config = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    pytest_opts = config["tool"]["pytest"]["ini_options"]
    assert any(marker.startswith("realdata:") for marker in pytest_opts["markers"])
    assert "realdata" not in pytest_opts.get("addopts", "")
