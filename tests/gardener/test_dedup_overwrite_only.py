"""dedup passes overwrite_only through to contradiction resolution (S-077)."""

import pytest

from agentmem.gardener import dedup
from agentmem.gardener.dedup import MergeError
from agentmem.models import Entity
from agentmem.store.duckdb_store import DuckDBStore


@pytest.fixture
def store():
    return DuckDBStore(":memory:")


@pytest.fixture
def calls(monkeypatch):
    seen: list[bool] = []

    def fake_resolve(store, registry, keys, **kwargs):
        seen.append(kwargs.get("overwrite_only", False))

    monkeypatch.setattr(dedup, "resolve", fake_resolve)
    return seen


def _two_entities(store, fixed_clock):
    ids = []
    for name in ("Ada Lovelace", "Ada Lovelace "):
        entity = Entity(
            entity_id=f"e{len(ids)}",
            name=name,
            norm_name=name.strip().lower(),
            type="person",
            created_at=fixed_clock.now(),
            updated_at=fixed_clock.now(),
        )
        ids.append(store.add_entity(entity).entity_id)
    return ids


def test_merge_passes_overwrite_only_true(store, fixed_clock, calls):
    winner, loser = _two_entities(store, fixed_clock)
    dedup.merge(store, winner, [loser], "t", 1.0, overwrite_only=True)
    assert calls == [True]


def test_merge_default_is_unchanged(store, fixed_clock, calls):
    winner, loser = _two_entities(store, fixed_clock)
    dedup.merge(store, winner, [loser], "t", 1.0)
    assert calls == [False]


def test_undo_passes_overwrite_only(store, fixed_clock, calls):
    winner, loser = _two_entities(store, fixed_clock)
    record = dedup.merge(store, winner, [loser], "t", 1.0)
    dedup.undo(store, record.merge_id, overwrite_only=True)
    assert calls == [False, True]


def test_undo_unknown_merge_still_raises(store):
    with pytest.raises(MergeError):
        dedup.undo(store, "nope", overwrite_only=True)
