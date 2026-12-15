"""S-062: one DatasetError type for every loader and downloader."""

from pathlib import Path

import pytest

import agentmem.eval.datasets as datasets
from agentmem.eval.datasets import _common, errors, locomo, longmemeval


def test_all_names_are_the_same_class():
    assert _common.DatasetError is errors.DatasetError
    assert datasets.DatasetError is errors.DatasetError


def test_message_form_is_sanitised_and_bounded():
    error = errors.DatasetError("bad\nthing " + "x" * 1000)
    assert "\n" not in str(error) and " " not in str(error)
    assert len(str(error)) <= 600


@pytest.mark.parametrize("module", [locomo, longmemeval])
def test_missing_file_is_caught_by_the_single_type(module, tmp_path: Path):
    with pytest.raises(datasets.DatasetError):
        module.load(tmp_path / "missing.json")
