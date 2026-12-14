import shutil
import subprocess
import tomllib
import zipfile
from importlib import resources
from pathlib import Path

import pytest

from agentmem.extract.predicates import Cardinality, PredicateRegistry

ROOT = Path(__file__).resolve().parents[2]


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


def test_shipped_toml_entries_and_synonyms_normalize_consistently(registry):
    raw = tomllib.loads(
        resources.files("agentmem.extract").joinpath("predicates.toml").read_text("utf-8")
    )
    single = {name for name, spec in raw.items() if spec["cardinality"] == "single"}
    multi = {name for name, spec in raw.items() if spec["cardinality"] == "multi"}
    assert "works_at" in single
    assert "authored" in multi

    for canonical, spec in raw.items():
        expected = Cardinality(spec["cardinality"])
        assert registry.normalize(canonical) == canonical
        assert registry.cardinality(canonical) is expected
        for synonym in spec.get("synonyms", ()):
            spaced = synonym.replace("_", " ").upper()
            assert registry.normalize(synonym) == canonical
            assert registry.normalize(spaced) == canonical
            assert registry.cardinality(spaced) is expected


def test_predicates_toml_ships_in_built_wheel(tmp_path):
    uv = shutil.which("uv")
    assert uv is not None, "uv executable must be on PATH to build the package wheel"
    subprocess.run(
        [uv, "build", "--wheel", "--offline", "--out-dir", str(tmp_path), str(ROOT)],
        check=True,
        capture_output=True,
        text=True,
    )
    wheels = list(tmp_path.glob("agentmem-*.whl"))
    assert len(wheels) == 1
    with zipfile.ZipFile(wheels[0]) as archive:
        assert "agentmem/extract/predicates.toml" in archive.namelist()
        data = tomllib.loads(archive.read("agentmem/extract/predicates.toml").decode("utf-8"))

    shipped = PredicateRegistry(data)
    assert shipped.cardinality("works_at") is Cardinality.SINGLE
    assert shipped.cardinality("authored") is Cardinality.MULTI
