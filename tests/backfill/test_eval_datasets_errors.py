from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from agentmem.eval.datasets.errors import DatasetError, describe, read_text


class _Sample(BaseModel):
    count: int


def test_dataset_error_formats_path_line_and_entry():
    path = Path("data.jsonl")
    plain = DatasetError(path, "bad record")
    assert str(plain) == "data.jsonl: bad record"
    assert (plain.path, plain.reason, plain.line, plain.entry) == (path, "bad record", None, None)

    detailed = DatasetError(path, "bad record", line=7, entry="q1")
    assert str(detailed) == "data.jsonl:7 (entry q1): bad record"
    assert (detailed.line, detailed.entry) == (7, "q1")


def test_describe_reports_field_and_root_validation_errors():
    with pytest.raises(ValidationError) as field_err:
        _Sample.model_validate({"count": "not-an-int"})
    field_text = describe(field_err.value)
    assert "count:" in field_text
    assert "not-an-int" not in field_text

    with pytest.raises(ValidationError) as root_err:
        _Sample.model_validate("not-a-dict")
    assert describe(root_err.value).startswith("entry:")


def test_read_text_reads_utf8_and_wraps_decode_and_os_errors(tmp_path):
    good = tmp_path / "good.txt"
    good.write_text("hello", encoding="utf-8")
    assert read_text(good) == "hello"

    bad_utf8 = tmp_path / "bad.bin"
    bad_utf8.write_bytes(b"\xff\xfe")
    with pytest.raises(DatasetError, match="not valid UTF-8"):
        read_text(bad_utf8)

    with pytest.raises(DatasetError, match="cannot read"):
        read_text(tmp_path / "missing.txt")
