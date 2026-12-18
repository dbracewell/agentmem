import pytest

from agentmem.config import ResolverSettings, Settings
from agentmem.extract.resolver import EntityResolver, Stage
from agentmem.store.duckdb_store import DuckDBStore


class CountingStore(DuckDBStore):
    list_calls = 0

    def list_entity_names(self):
        self.list_calls += 1
        return super().list_entity_names()


@pytest.fixture
def store(fixed_clock, hashing_embedder):
    store = CountingStore(
        ":memory:",
        embed_dim=hashing_embedder.dim,
        embed_model_id=hashing_embedder.model_id,
        clock=fixed_clock,
    )
    yield store
    store.close()


def make(store, embedder, clock, **settings):
    return EntityResolver(store, embedder, ResolverSettings(**settings), clock=clock)


def test_many_mentions_list_entity_names_once(store, hashing_embedder, fixed_clock):
    resolver = make(store, hashing_embedder, fixed_clock)
    for i in range(30):
        resolver.resolve(f"Entity number{i} alpha{i}", "thing")
    store.list_calls = 0
    for i in range(30):
        assert resolver.resolve(f"Entity, number{i} alpha{i}", "thing").stage is Stage.LEXICAL
    assert store.list_calls == 0
    resolver2 = make(store, hashing_embedder, fixed_clock)
    for i in range(30):
        resolver2.resolve(f"Entity number{i}-alpha{i}", "thing")
    assert store.list_calls == 1


def test_created_and_aliased_names_are_found_without_rebuild(store, hashing_embedder, fixed_clock):
    resolver = make(store, hashing_embedder, fixed_clock)
    first = resolver.resolve("Acme Rocket-Works", "company")
    resolver.resolve("Acme Rocket Works", "company")  # lexical: stores alias, builds the index
    store.list_calls = 0
    # Found by lexical stage via the created entity and then via the new alias.
    again = resolver.resolve("Acme Rocket, Works", "company")
    assert again.entity.entity_id == first.entity.entity_id
    second = resolver.resolve("Zed Quux Corporation", "company")
    assert second.created
    third = resolver.resolve("Zed-Quux Corporation", "company")
    assert (third.stage, third.entity.entity_id) == (Stage.LEXICAL, second.entity.entity_id)
    assert store.list_calls == 0


def test_external_merge_is_reflected_on_the_next_resolve(store, hashing_embedder, fixed_clock):
    resolver = make(store, hashing_embedder, fixed_clock)
    first = resolver.resolve("Alpha Beta Gamma", "thing")
    second = resolver.resolve("Delta Epsilon Zeta", "thing")
    resolver.resolve("Alpha-Beta Gamma", "thing")
    assert store.list_calls == 1

    store.set_canonical(second.entity.entity_id, first.entity.entity_id)

    result = resolver.resolve("Delta-Epsilon Zeta", "thing")
    assert store.list_calls == 2
    assert result.stage is Stage.LEXICAL
    assert result.entity.entity_id == first.entity.entity_id


def test_type_aliases_make_synonymous_types_compatible(store, hashing_embedder, fixed_clock):
    resolver = make(store, hashing_embedder, fixed_clock, type_aliases={"organization": "org"})
    one = resolver.resolve("Acme Corp", "Org")
    two = resolver.resolve("Acme Corp", "Organization")
    three = resolver.resolve("Acme-Corp", "Organization")
    assert not two.created and two.entity.entity_id == one.entity.entity_id
    assert three.entity.entity_id == one.entity.entity_id
    assert one.entity.type == "org"


def test_without_aliases_types_stay_distinct(store, hashing_embedder, fixed_clock):
    resolver = EntityResolver(store, hashing_embedder, Settings().resolver, clock=fixed_clock)
    one = resolver.resolve("Acme Corp", "Org")
    two = resolver.resolve("Acme Corp", "Organization")
    assert two.created and two.entity.entity_id != one.entity.entity_id
