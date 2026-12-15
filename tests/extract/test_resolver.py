import threading
from datetime import timedelta

import pytest

from agentmem.config import ResolverSettings, Settings
from agentmem.extract.resolver import EntityResolver, Stage, lexical_key, trigram_jaccard
from agentmem.models import AliasSource, Entity, EntityAlias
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


def test_lexical_threshold_boundary_from_settings(store, hashing_embedder, fixed_clock):
    known = "Postgres Database Server"
    variant = "Postgres Database Servers"
    score = trigram_jaccard(lexical_key(known), lexical_key(variant))
    assert 0.85 <= score < 1.0

    at_threshold = EntityResolver(
        store,
        hashing_embedder,
        ResolverSettings(lexical_threshold=score, vector_threshold=1.0),
        clock=fixed_clock,
    )
    entity = at_threshold.resolve(known, "software").entity
    matched = at_threshold.resolve(variant, "software")
    assert matched.stage is Stage.LEXICAL
    assert matched.score == pytest.approx(score)
    assert matched.entity.entity_id == entity.entity_id

    strict = EntityResolver(
        store,
        hashing_embedder,
        ResolverSettings(lexical_threshold=min(1.0, score + 0.01), vector_threshold=1.0),
        clock=fixed_clock,
    )
    # Cosine similarity of ("Postgres Database Server", "Postgres Database Serverz") is 2/3 < 1.0,
    # and lexical score is below lexical_threshold, so a new entity must be created.
    other_variant = "Postgres Database Serverz"
    assert trigram_jaccard(lexical_key(known), lexical_key(other_variant)) == pytest.approx(score)
    created = strict.resolve(other_variant, "software")
    assert created.created
    assert created.entity.entity_id != entity.entity_id


def test_vector_threshold_exact_boundary_from_settings(store, hashing_embedder, fixed_clock):
    # "Ada Lovelace" and "Ada Byron" share 1 of 2 words -> exact cosine similarity 0.5.
    at_threshold = EntityResolver(
        store,
        hashing_embedder,
        ResolverSettings(lexical_threshold=1.0, vector_threshold=0.5),
        clock=fixed_clock,
    )
    ada = at_threshold.resolve("Ada Lovelace", "person").entity

    matched = at_threshold.resolve("Ada Byron", "person")
    assert (matched.stage, matched.entity.entity_id) == (Stage.VECTOR, ada.entity_id)
    assert matched.score == pytest.approx(0.5)

    above_threshold = EntityResolver(
        store,
        hashing_embedder,
        ResolverSettings(lexical_threshold=1.0, vector_threshold=0.51),
        clock=fixed_clock,
    )
    created = above_threshold.resolve("Ada King", "person")
    assert created.created
    assert created.entity.entity_id != ada.entity_id


def test_exact_and_lexical_stages_do_not_call_embedder(store, hashing_embedder, fixed_clock):
    calls: list[list[str]] = []

    class CountingEmbedder:
        dim = hashing_embedder.dim
        model_id = hashing_embedder.model_id

        def embed(self, texts):
            calls.append(list(texts))
            return hashing_embedder.embed(texts)

    resolver = EntityResolver(store, CountingEmbedder(), Settings().resolver, clock=fixed_clock)
    entity = resolver.resolve("Acme, Inc.", "organization").entity
    assert len(calls) == 1

    exact = resolver.resolve("acme, inc.", "organization")
    assert (exact.stage, exact.entity.entity_id) == (Stage.EXACT, entity.entity_id)
    assert len(calls) == 1

    lexical = resolver.resolve("Acme Inc", "organization")
    assert (lexical.stage, lexical.entity.entity_id) == (Stage.LEXICAL, entity.entity_id)
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("mention", "expected_stage"),
    [
        ("Mercury Project", Stage.EXACT),
        ("Mercury-Project", Stage.LEXICAL),
        ("Project Mercury", Stage.VECTOR),
    ],
)
def test_compatible_type_normalization_matches_across_stages(resolver, mention, expected_stage):
    entity = resolver.resolve("Mercury Project", "Open_Source-Project").entity
    assert entity.type == "open source project"

    result = resolver.resolve(mention, "  OPEN  source_project ")
    assert (result.stage, result.entity.entity_id) == (expected_stage, entity.entity_id)


def test_incompatible_type_does_not_match_alias_or_block_compatible_entity(
    resolver, store, hashing_embedder, fixed_clock
):
    planet = add(store, hashing_embedder, fixed_clock, "Mercury", type="planet")
    store.add_alias(
        EntityAlias(
            entity_id=planet.entity_id,
            alias="First Planet",
            norm_alias="first planet",
            added_at=fixed_clock.now(),
        )
    )
    project = add(store, hashing_embedder, fixed_clock, "Mercury", type="project")
    add(store, hashing_embedder, fixed_clock, "Postgres Database Server", type="planet")
    software = add(
        store, hashing_embedder, fixed_clock, "Postgres Database Server", type="software"
    )

    # Alias of an incompatible type must not match.
    unrelated = resolver.resolve("First Planet", "project")
    assert unrelated.created and unrelated.entity.entity_id != planet.entity_id

    # Exact stage skips the older incompatible entity and matches the compatible one.
    exact = resolver.resolve("Mercury", "project")
    assert (exact.stage, exact.entity.entity_id) == (Stage.EXACT, project.entity_id)

    # Lexical stage skips the older incompatible entity and matches the compatible one.
    lexical = resolver.resolve("Postgres Database Servers", "software")
    assert (lexical.stage, lexical.entity.entity_id) == (Stage.LEXICAL, software.entity_id)


def test_lexical_stage_matches_existing_aliases_and_picks_best_or_oldest(
    store, hashing_embedder, fixed_clock
):
    resolver = EntityResolver(
        store,
        hashing_embedder,
        ResolverSettings(lexical_threshold=0.75, vector_threshold=0.99),
        clock=fixed_clock,
    )
    older = add(store, hashing_embedder, fixed_clock, "Alpha", type="software")
    store.add_alias(
        EntityAlias(
            entity_id=older.entity_id,
            alias="Postgres Database Server",
            norm_alias="postgres database server",
            added_at=fixed_clock.now(),
        )
    )
    newer = add(
        store,
        hashing_embedder,
        fixed_clock,
        "Postgres Database Server",
        type="software",
    )

    # Tie at identical score goes to the oldest canonical entity (matched via its alias).
    tied = resolver.resolve("Postgres Database Servers", "software")
    assert (tied.stage, tied.entity.entity_id) == (Stage.LEXICAL, older.entity_id)

    # Strictly higher score beats an older lower-scoring candidate.
    better = add(
        store,
        hashing_embedder,
        fixed_clock,
        "Postgres Database Cluster",
        type="software",
    )
    best = resolver.resolve("Postgres Database Clusters", "software")
    assert (best.stage, best.entity.entity_id) == (Stage.LEXICAL, better.entity_id)
    assert best.entity.entity_id != newer.entity_id


def test_vector_match_stores_stripped_extracted_alias_and_reuses_exact_stage(resolver, store):
    entity = resolver.resolve("Lovelace Ada", "person").entity

    first = resolver.resolve("  Ada Lovelace  ", "person")
    assert (first.stage, first.entity.entity_id) == (Stage.VECTOR, entity.entity_id)
    stored_aliases = store.list_aliases(entity.entity_id)
    assert len(stored_aliases) == 1
    assert stored_aliases[0].alias == "Ada Lovelace"
    assert stored_aliases[0].norm_alias == "ada lovelace"
    assert stored_aliases[0].source is AliasSource.EXTRACTED

    second = resolver.resolve("ada lovelace", "person")
    assert (second.stage, second.entity.entity_id) == (Stage.EXACT, entity.entity_id)
    assert len(store.list_aliases(entity.entity_id)) == 1


def test_merged_member_aliases_and_chained_merges_resolve_to_canonical_and_store_alias(
    resolver, store, hashing_embedder, fixed_clock
):
    winner = add(store, hashing_embedder, fixed_clock, "Canonical Winner", type="software")
    middle = add(
        store,
        hashing_embedder,
        fixed_clock,
        "Middle Member",
        type="software",
        canonical_id=winner.entity_id,
    )
    leaf = add(
        store,
        hashing_embedder,
        fixed_clock,
        "Leaf Member",
        type="software",
        canonical_id=middle.entity_id,
    )
    store.add_alias(
        EntityAlias(
            entity_id=leaf.entity_id,
            alias="Legacy Alias",
            norm_alias="legacy alias",
            added_at=fixed_clock.now(),
        )
    )

    exact = resolver.resolve("Legacy Alias", "software")
    assert (exact.stage, exact.entity.entity_id) == (Stage.EXACT, winner.entity_id)

    lexical = resolver.resolve("Legacy-Alias", "software")
    assert (lexical.stage, lexical.entity.entity_id) == (Stage.LEXICAL, winner.entity_id)

    vector = resolver.resolve("Member Leaf", "software")
    assert (vector.stage, vector.entity.entity_id) == (Stage.VECTOR, winner.entity_id)

    # Variant aliases are stored directly on the canonical entity.
    winner_aliases = [
        a.alias for a in store.list_aliases(winner.entity_id) if a.entity_id == winner.entity_id
    ]
    assert set(winner_aliases) == {"Legacy-Alias", "Member Leaf"}
    assert resolver.resolve("Member Leaf", "software").stage is Stage.EXACT


def test_vector_stage_resolves_canonical_without_embedding_via_merged_member(
    resolver, store, hashing_embedder, fixed_clock
):
    winner = store.add_entity(
        Entity(
            name="Canonical Host",
            norm_name="canonical host",
            type="project",
            embedding=None,
            created_at=fixed_clock.now(),
            updated_at=fixed_clock.now(),
        )
    )
    add(store, hashing_embedder, fixed_clock, "Old Name", canonical_id=winner.entity_id)

    result = resolver.resolve("Name Old", "project")
    assert (result.stage, result.entity.entity_id) == (Stage.VECTOR, winner.entity_id)
    assert aliases(store, winner) == ["Name Old"]


def test_vector_stage_keeps_different_numbers_apart_even_at_high_cosine(resolver):
    known = "Alpha Beta Gamma Delta Epsilon Zeta Eta Theta 2023"
    other = "Theta Eta Zeta Epsilon Delta Gamma Beta Alpha 2024"
    # Low trigram Jaccard (cannot match lexically), but 8/9 (~0.889 >= 0.88) cosine similarity.
    assert trigram_jaccard(lexical_key(known), lexical_key(other)) < 0.85

    first = resolver.resolve(known, "report").entity
    second = resolver.resolve(other, "report")

    assert second.created
    assert second.entity.entity_id != first.entity_id


def test_concurrent_resolve_creates_single_entity(resolver, store):
    barrier = threading.Barrier(8)
    results = []

    def worker():
        barrier.wait()
        results.append(resolver.resolve("Concurrent Entity", "project"))

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    entity_ids = {result.entity.entity_id for result in results}
    assert len(entity_ids) == 1
    assert sum(1 for result in results if result.stage is Stage.CREATED) == 1
    assert sum(1 for result in results if result.stage is Stage.EXACT) == 7
    assert len(store.find_entities("Concurrent Entity")) == 1
