import re

import pytest

from agentmem.ids import new_id


def test_id_form():
    assert re.fullmatch(r"clm_[0-9A-HJKMNP-TV-Z]{26}", new_id("clm"))


def test_ids_are_unique():
    ids = {new_id("doc") for _ in range(10_000)}
    assert len(ids) == 10_000


def test_ids_sort_by_time(monkeypatch):
    monkeypatch.setattr("time.time_ns", lambda: 1_000_000)
    first = new_id("e")
    monkeypatch.setattr("time.time_ns", lambda: 2_000_000)
    assert first < new_id("e")


@pytest.mark.parametrize("prefix", ["", "A", "a_b", "1a", "a b"])
def test_invalid_prefix(prefix):
    with pytest.raises(ValueError):
        new_id(prefix)
