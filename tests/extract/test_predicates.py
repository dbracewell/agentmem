import pytest

from agentmem.extract.predicates import Cardinality, PredicateRegistry


@pytest.fixture(scope="module")
def registry():
    return PredicateRegistry.load()


@pytest.mark.parametrize(
    "variant",
    [
        "works_at",
        "Works At",
        "WORKS AT",
        "  works \t at  ",
        "works-at",
        "works__at.",
        "worksAt",
        "WorksAt",
        "WORKSAT",
        "works for",
        "Employed By",
        "employedBy",
        "ｗｏｒｋｓ　ａｔ",  # full-width letters and ideographic space
    ],
)
def test_variants_normalize_to_one_predicate(registry, variant):
    assert registry.normalize(variant) == "works_at"
    assert registry.cardinality(variant) is Cardinality.SINGLE


@pytest.mark.parametrize("name", ["authored", "Wrote", "author of", "AuthorOf"])
def test_multi_valued_example(registry, name):
    assert registry.normalize(name) == "authored"
    assert registry.cardinality(name) is Cardinality.MULTI


def test_inverse_relation_is_not_a_synonym(registry):
    assert registry.normalize("authored by") == "authored_by"


@pytest.mark.parametrize("variant", ["mentors at", "Mentors-At", "mentorsAt", "MENTORS_AT"])
def test_unknown_predicates_are_normalized_and_multi(registry, variant):
    assert registry.normalize(variant) == "mentors_at"
    assert registry.cardinality(variant) is Cardinality.MULTI


def test_camel_case_is_not_split_inside_a_phrase(registry):
    assert registry.normalize("has GitHub repo") == "has_github_repo"


def test_normalize_is_idempotent_and_keeps_non_latin_words(registry):
    for name in ["Works For", "HTTPServer", "नौकरी करता", "Ünited with"]:
        once = registry.normalize(name)
        assert registry.normalize(once) == once
    assert registry.normalize("HTTPServer") == "http_server"
    assert registry.normalize("नौकरी करता") == "नौकरी_करता"


@pytest.mark.parametrize("name", ["", "   ", "_-_"])
def test_empty_names_are_rejected(registry, name):
    with pytest.raises(ValueError):
        registry.normalize(name)


def test_default_cardinality_is_configurable():
    registry = PredicateRegistry.load(default_cardinality=Cardinality.SINGLE)
    assert registry.cardinality("mentors") is Cardinality.SINGLE
    assert registry.cardinality("authored") is Cardinality.MULTI


@pytest.mark.parametrize(
    "specs",
    [
        {"a": {"cardinality": "many"}},
        {"a": {"cardinality": "single", "synonym": ["b"]}},
        {"a": {}},
        {"a": {"cardinality": "single", "synonyms": ["c"]}, "b": {"cardinality": "multi",
                                                                  "synonyms": ["C"]}},
        {"a": {"cardinality": "single", "synonyms": ["b"]}, "b": {"cardinality": "multi"}},
    ],
)
def test_invalid_specs_are_rejected(specs):
    with pytest.raises(ValueError):
        PredicateRegistry(specs)
