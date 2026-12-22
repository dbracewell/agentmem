"""iter_json_array and the real_data fixture."""

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from agentmem.eval.datasets._common import DatasetError, iter_json_array

HOW = "download it again"


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "data.json"
    path.write_text(text, encoding="utf-8")
    return path


def read(path: Path, block: int = 4) -> list:
    return list(iter_json_array(path, HOW, block_chars=block))


@pytest.mark.parametrize("block", [1, 2, 3, 7, 64, 1 << 20])
def test_elements_split_across_blocks(tmp_path: Path, block: int) -> None:
    items = [{"a": [1, 2, {"b": "x" * 20}]}, 12345, -1.5e3, "héllo ✓", None, True, [], {}]
    path = write(tmp_path, json.dumps(items, indent=1))
    assert read(path, block) == items


def test_brackets_and_commas_inside_strings(tmp_path: Path) -> None:
    items = ["]", ",", '"],[', "a,]b\\", {"k]": "v,["}]
    assert read(write(tmp_path, json.dumps(items)), 2) == items


def test_empty_array(tmp_path: Path) -> None:
    assert read(write(tmp_path, " [ \n ] \n")) == []


def test_number_at_block_end_is_not_cut(tmp_path: Path) -> None:
    assert read(write(tmp_path, "[1234567,89]"), 3) == [1234567, 89]


@pytest.mark.parametrize("text", ["[1, 2", "[1, 2,", '[{"a": 1}', '["abc', "["])
def test_truncated_file(tmp_path: Path, text: str) -> None:
    path = write(tmp_path, text)
    with pytest.raises(DatasetError) as info:
        read(path)
    assert str(path) in str(info.value)
    assert "offset" in str(info.value)


@pytest.mark.parametrize("text", ['{"a": 1}', '"x"', "42", ""])
def test_non_array_top_level(tmp_path: Path, text: str) -> None:
    path = write(tmp_path, text)
    with pytest.raises(DatasetError, match="offset") as info:
        read(path)
    assert str(path) in str(info.value)


@pytest.mark.parametrize("text", ["[1 2]", "[1,, 2]", "[1, x]", "[1] 2", "[1,]"])
def test_bad_content_carries_path_and_offset(tmp_path: Path, text: str) -> None:
    path = write(tmp_path, text)
    with pytest.raises(DatasetError) as info:
        read(path)
    assert str(path) in str(info.value)
    assert "offset" in str(info.value)


def test_offset_points_at_the_problem(tmp_path: Path) -> None:
    path = write(tmp_path, "[1, 2, x]")
    with pytest.raises(DatasetError, match="offset 7"):
        read(path, 2)


def test_invalid_utf8_reports_file_byte_offset(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_bytes(b'["' + b"a" * 20000 + b"\xff" + b'"]')
    with pytest.raises(DatasetError, match="byte offset 20002") as info:
        list(iter_json_array(path, HOW))
    assert str(path) in str(info.value)


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match=HOW):
        list(iter_json_array(tmp_path / "nope.json", HOW))


def test_early_stop_reads_little(tmp_path: Path) -> None:
    path = tmp_path / "big.json"
    with path.open("w", encoding="utf-8") as file:
        file.write("[")
        for index in range(20000):
            file.write(("," if index else "") + json.dumps({"i": index, "pad": "x" * 100}))
        file.write("]")
    reads: list[int] = []
    real_open = Path.open

    def spy(self: Path, *args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        handle = real_open(self, *args, **kwargs)  # type: ignore[call-overload]
        if self == path:
            original = handle.read

            def counted(size: int = -1) -> str:
                block = original(size)
                reads.append(len(block))
                return block

            handle.read = counted  # type: ignore[method-assign]
        return handle

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Path, "open", spy)
        stream = iter_json_array(path, HOW, block_chars=1024)
        first = [next(stream) for _ in range(3)]
        stream.close()
    assert [item["i"] for item in first] == [0, 1, 2]
    assert sum(reads) < 8 * 1024
    assert path.stat().st_size > 2_000_000


@pytest.fixture
def repo_root(tmp_path: Path) -> Path:
    return tmp_path


def test_real_data_skips_when_absent(real_data: Callable[[str], Path]) -> None:
    with pytest.raises(pytest.skip.Exception, match="real dataset not present"):
        real_data("sub/here.json")


def test_real_data_returns_path_when_present(
    real_data: Callable[[str], Path], repo_root: Path
) -> None:
    target = repo_root / "eval" / "data" / "sub" / "here.json"
    target.parent.mkdir(parents=True)
    target.write_text("[]", encoding="utf-8")
    assert real_data("sub/here.json") == target


def test_oversized_integer_is_a_dataset_error_with_path_and_offset(tmp_path: Path) -> None:
    path = write(tmp_path, "[1, " + "9" * 5000 + "]")
    with pytest.raises(DatasetError) as caught:
        read(path, block=1 << 20)
    assert str(path) in str(caught.value)
    assert "offset 4" in str(caught.value)
    assert not isinstance(caught.value.__cause__, DatasetError)
