"""Blocking in ``dedup.find_candidates`` (S-023): what may become a merge candidate.

A pair needs the same type, an embedding cosine at or above ``threshold`` and name
similarity at or above ``lexical_threshold``; the winner is the older entity.
"""

from datetime import timedelta

import pytest

from agentmem.embed.hashing import HashingEmbedder
from agentmem.gardener.dedup import find_candidates
from agentmem.models import Entity
from agentmem.store.duckdb_store import DuckDBStore

EMBEDDER = HashingEmbedder()


@pytest.fixture
def store(fixed_clock):
    with DuckDBStore(
        ":memory:", clock=fixed_clock, embed_model_id=EMBEDDER.model_id, embed_dim=EMBEDDER.dim
    ) as opened:
        yield opened


@pytest.fixture
def add_entity(store, fixed_clock):
    def add(name, type="person"):
        fixed_clock.advance(timedelta(seconds=1))
        now = fixed_clock.now()
        vec = [float(x) for x in EMBEDDER.embed([name])[0]]
        return store.add_entity(
            Entity(
                name=name,
                norm_name=name.lower(),
                type=type,
                embedding=vec,
                created_at=now,
                updated_at=now,
            )
        )

    return add


def test_close_pair_is_a_candidate_oldest_first(store, add_entity):
    first = add_entity("Acme Corporation Ltd", "org")
    second = add_entity("Acme Corporation Ltd.", "org")
    found = find_candidates(store, threshold=0.9, lexical_threshold=0.6)
    assert [(c.winner, c.loser) for c in found] == [(first.entity_id, second.entity_id)]
    assert found[0].score >= 0.9 and found[0].lexical >= 0.6


def test_different_types_are_never_candidates(store, add_entity):
    add_entity("Acme Corporation Ltd", "org")
    add_entity("Acme Corporation Ltd.", "person")
    assert find_candidates(store, threshold=0.0, lexical_threshold=0.0) == []


def test_pair_below_either_threshold_is_never_a_candidate(store, add_entity):
    # "Alice Johnson"/"Alice Smith": cosine 0.5, name similarity 0.3.
    add_entity("Alice Johnson")
    add_entity("Alice Smith")
    assert find_candidates(store, threshold=0.6, lexical_threshold=0.0) == []
    assert find_candidates(store, threshold=0.0, lexical_threshold=0.4) == []
    assert len(find_candidates(store, threshold=0.4, lexical_threshold=0.2)) == 1
