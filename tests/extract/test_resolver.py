from datetime import timedelta

import pytest

from agentmem.config import ResolverSettings, Settings
from agentmem.extract.resolver import EntityResolver, Stage, lexical_key, trigram_jaccard
from agentmem.models import Entity, EntityAlias
from agentmem.store.duckdb_store import DuckDBStore


@pytest.fixture
def store(fixed_clock, hashing_embedder):
    store = DuckDBStore(
        ":memory:",
        embed_dim=hashing_embedder.dim,
        embed_model_id=hashing_embedder.model_id,
        clock=fixed_clock,
    )
    yield store
    store.close()


@pytest.fixture
def resolver(store, hashing_embedder, fixed_clock):
    return EntityResolver(store, hashing_embedder, Settings().resolver, clock=fixed_clock)


def aliases(store, entity):
    return [alias.alias for alias in store.list_aliases(entity.entity_id)]


def add(store, embedder, clock, name, type="project", **fields):
    clock.advance(timedelta(seconds=1))
    return store.add_entity(
        Entity(
            name=name,
            norm_name=name,
            type=type,
            embedding=embedder.embed([name])[0].tolist(),
            created_at=clock.now(),
            updated_at=clock.now(),
            **fields,
        )
    )


def test_unknown_mention_creates_an_entity(resolver, store):
    result = resolver.resolve("  Ada Lovelace ", "Person")

    assert result.created and result.stage is Stage.CREATED and result.score == 0.0
    assert store.get_entity(result.entity.entity_id) == result.entity
    assert (result.entity.name, result.entity.type) == ("Ada Lovelace", "person")
    assert result.entity.embedding is not None


def test_exact_name_ignores_case_and_spacing(resolver, store):
    first = resolver.resolve("Ada Lovelace", "person")
    result = resolver.resolve("ada   LOVELACE", "Person")

    assert (result.stage, result.score) == (Stage.EXACT, 1.0)
    assert result.entity.entity_id == first.entity.entity_id
    assert aliases(store, first.entity) == []


def test_exact_stage_matches_an_alias(resolver, store, fixed_clock):
    entity = resolver.resolve("PostgreSQL", "software").entity
    store.add_alias(
        EntityAlias(
            entity_id=entity.entity_id, alias="PG", norm_alias="pg", added_at=fixed_clock.now()
        )
    )

    result = resolver.resolve("pg", "software")

    assert (result.stage, result.entity.entity_id) == (Stage.EXACT, entity.entity_id)


@pytest.mark.parametrize(
    ("known", "variant"),
    [("Acme, Inc.", "Acme Inc"), ("Node.js", "NodeJS"), ("scikit-learn", "Scikit Learn")],
)
def test_lexical_stage_ignores_punctuation(resolver, store, known, variant):
    entity = resolver.resolve(known, "software").entity

    result = resolver.resolve(variant, "software")

    assert (result.stage, result.score) == (Stage.LEXICAL, 1.0)
    assert result.entity.entity_id == entity.entity_id
    assert aliases(store, entity) == [variant]


def test_lexical_stage_matches_similar_trigrams_and_stores_the_alias(resolver, store):
    entity = resolver.resolve("Postgres Database Server", "software").entity

    result = resolver.resolve("Postgres Database Servers", "software")

    assert result.stage is Stage.LEXICAL and 0.85 <= result.score < 1.0
    assert result.entity.entity_id == entity.entity_id
    assert aliases(store, entity) == ["Postgres Database Servers"]
    assert resolver.resolve("postgres database servers", "software").stage is Stage.EXACT


def test_vector_stage_matches_and_stores_the_alias(resolver, store):
    entity = resolver.resolve("Lovelace Ada", "person").entity

    result = resolver.resolve("Ada Lovelace", "person")

    assert result.stage is Stage.VECTOR and result.score == pytest.approx(1.0)
    assert result.entity.entity_id == entity.entity_id
    assert aliases(store, entity) == ["Ada Lovelace"]


def test_mention_below_both_thresholds_creates_an_entity(resolver, store):
    first = resolver.resolve("Ada Lovelace", "person").entity

    result = resolver.resolve("Ada Byron", "person")

    assert result.created
    assert result.entity.entity_id != first.entity_id
    assert aliases(store, first) == []


@pytest.mark.parametrize("variant", ["Mercury Project", "Mercury Projects", "Project Mercury"])
def test_every_stage_requires_a_compatible_type(resolver, variant):
    first = resolver.resolve("Mercury Project", "project").entity

    result = resolver.resolve(variant, "planet")

    assert result.created and result.entity.entity_id != first.entity_id


def test_vector_stage_looks_past_many_incompatible_entities(
    resolver, store, hashing_embedder, fixed_clock
):
    for number in range(25):
        add(store, hashing_embedder, fixed_clock, "Lovelace Ada", type=f"kind{number}")
    wanted = add(store, hashing_embedder, fixed_clock, "Lovelace Ada", type="person")

    result = resolver.resolve("Ada Lovelace", "person")

    assert (result.stage, result.entity.entity_id) == (Stage.VECTOR, wanted.entity_id)


@pytest.mark.parametrize(
    ("known", "other"),
    [
        ("Finance Committee Annual Report 2023", "Finance Committee Annual Report 2024"),
        ("Python 3.11", "Python 31.1"),
        ("C++", "C#"),
        ("C", "C++"),
    ],
)
def test_fuzzy_stages_keep_different_numbers_and_symbols_apart(resolver, known, other):
    first = resolver.resolve(known, "software").entity

    result = resolver.resolve(other, "software")

    assert result.created and result.entity.entity_id != first.entity_id


@pytest.mark.parametrize(
    ("mention", "stage"),
    [
        ("Old Name", Stage.EXACT),
        ("Old-Name", Stage.LEXICAL),
        ("Name Old", Stage.VECTOR),
    ],
)
def test_results_resolve_to_the_canonical_entity(
    resolver, store, hashing_embedder, fixed_clock, mention, stage
):
    winner = add(store, hashing_embedder, fixed_clock, "Winner")
    add(store, hashing_embedder, fixed_clock, "Old Name", canonical_id=winner.entity_id)

    result = resolver.resolve(mention, "project")

    assert (result.stage, result.entity.entity_id) == (stage, winner.entity_id)


def test_thresholds_come_from_settings(store, hashing_embedder, fixed_clock):
    lenient = EntityResolver(
        store,
        hashing_embedder,
        ResolverSettings(lexical_threshold=1.0, vector_threshold=0.4),
        clock=fixed_clock,
    )
    entity = lenient.resolve("Ada Lovelace", "person").entity

    result = lenient.resolve("Ada Byron", "person")

    assert (result.stage, result.entity.entity_id) == (Stage.VECTOR, entity.entity_id)
    assert result.score == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("name", "entity_type"), [("  ", "person"), ("--", "person"), ("Ada", "_")]
)
def test_names_and_types_without_a_word_are_rejected(resolver, name, entity_type):
    with pytest.raises(ValueError, match="letter or digit"):
        resolver.resolve(name, entity_type)


def test_lexical_helpers():
    assert lexical_key("Qwen-2.5, Inc.") == "qwen 2.5 inc"
    assert trigram_jaccard("abc", "abc") == 1.0
    assert trigram_jaccard("abc", "xyz") == 0.0
