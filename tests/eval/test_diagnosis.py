"""Gold-answer matching and miss diagnosis on a small in-memory engine."""

from datetime import UTC, datetime

import pytest

from agentmem.config import Settings
from agentmem.engine import MemoryEngine
from agentmem.eval.diagnosis import Stage, diagnose, gold_matcher
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.routing import ModelRouter, TaskClass
from agentmem.models import ClaimStatus

OLD = datetime(2024, 1, 1, tzinfo=UTC)
NEW = datetime(2024, 6, 1, tzinfo=UTC)
BETWEEN = datetime(2024, 3, 1, tzinfo=UTC)


def claims_reply(obj):
    return {
        "claims": [
            {
                "subject": "Alice",
                "subject_type": "person",
                "predicate": "lives_in",
                "object": obj,
                "object_type": "place",
                "temporal_anchor": None,
                "confidence": 0.9,
                "quote": f"Alice lives in {obj}.",
            }
        ]
    }


@pytest.fixture
def llm():
    return ScriptedLLM(model_id="scripted-x")


@pytest.fixture
def eng(llm, hashing_embedder):
    router = ModelRouter(small={task: llm for task in TaskClass})
    with MemoryEngine.open(
        Settings(db_path=":memory:"), embedder=hashing_embedder, router=router
    ) as opened:
        yield opened


def observe(eng, llm, text, at, reply):
    llm.queue(reply)
    eng.add_observation(text, observed_at=at)


def test_matcher_phrase_and_content_words():
    match = gold_matcher("the port of 9200")
    assert match is not None
    assert match("DEFAULT_PORT = 9200 for the port")  # all content words, any order
    assert not match("port 8710")
    phrase = gold_matcher("New York")
    assert phrase is not None
    assert phrase("She moved to new york.")
    assert phrase("York is new")  # all content words
    assert not phrase("Newark")


def test_matcher_is_whole_word():
    match = gold_matcher("9200")
    assert match is not None
    assert not match("port 92001")
    assert match("port: 9200.")


def test_matcher_rejects_unusable_gold():
    assert gold_matcher("") is None
    assert gold_matcher("the of a") is None
    assert gold_matcher("a b c") is None
    assert gold_matcher("5") is None
    assert gold_matcher("C++") is None
    assert gold_matcher("one two three four five six seven eight nine") is None
    assert gold_matcher("one two three four five six seven eight") is not None
    assert gold_matcher("the one and two three of four five six seven eight") is not None
    assert gold_matcher("one one two three four five six seven eight") is not None


def test_matcher_edge_cases():
    phrase = gold_matcher("New York")
    assert phrase is not None
    assert not phrase("New Yorks")
    assert not phrase("New Yorker")
    assert phrase("new-york")
    punct = gold_matcher("foo-bar")
    assert punct is not None
    assert punct("FOO, bar!")
    assert punct("bar and foo")
    stop = gold_matcher("in a 9200")
    assert stop is not None
    assert stop("9200")


def test_found(eng, llm):
    observe(eng, llm, "Alice lives in Paris.", OLD, claims_reply("Paris"))
    ids = [c.claim_id for c in eng.current_state("Alice")]
    result = diagnose(eng, "Paris", ids, None)
    assert result.stage is Stage.FOUND
    assert result.claims_with_answer == 1
    assert result.retrieved_with_answer == 1
    assert result.source_has_answer


def test_retrieval(eng, llm):
    observe(eng, llm, "Alice lives in Paris.", OLD, claims_reply("Paris"))
    assert diagnose(eng, "Paris", [], None).stage is Stage.RETRIEVAL


def test_contradiction_when_superseded_or_not_yet_valid(eng, llm):
    observe(eng, llm, "Alice lives in Paris.", OLD, claims_reply("Paris"))
    observe(eng, llm, "Alice lives in Berlin.", NEW, claims_reply("Berlin"))
    assert diagnose(eng, "Paris", [], None).stage is Stage.CONTRADICTION
    assert diagnose(eng, "Berlin", [], BETWEEN).stage is Stage.CONTRADICTION
    assert diagnose(eng, "Paris", [], BETWEEN).stage is Stage.RETRIEVAL


def test_extraction(eng, llm):
    observe(eng, llm, "Alice lives in Paris.", OLD, {"claims": []})
    result = diagnose(eng, "Paris", [], None)
    assert result.stage is Stage.EXTRACTION
    assert result.source_has_answer
    assert result.claims_with_answer == 0


def test_not_in_source(eng, llm):
    observe(eng, llm, "Alice lives in Paris.", OLD, claims_reply("Paris"))
    result = diagnose(eng, "Tokyo", [], None)
    assert result.stage is Stage.NOT_IN_SOURCE
    assert not result.source_has_answer


def test_unknown_for_unusable_gold(eng):
    assert diagnose(eng, "the", [], None).stage is Stage.UNKNOWN


def test_evidence_is_read_only_and_honours_as_of(eng, llm):
    observe(eng, llm, "Alice lives in Paris.", OLD, claims_reply("Paris"))
    observe(eng, llm, "Alice lives in Berlin.", NEW, claims_reply("Berlin"))
    before = eng.stats()
    match = gold_matcher("Paris")
    assert match is not None
    now = eng.evidence(match)
    then = eng.evidence(match, as_of=BETWEEN)
    assert len(now.claims) == len(then.claims) == 1
    assert now.current_ids == []
    assert then.current_ids == [then.claims[0].version_id]
    assert eng.stats() == before


def test_found_accepts_version_id_and_beats_contradiction(eng, llm):
    observe(eng, llm, "Alice lives in Paris.", OLD, claims_reply("Paris"))
    observe(eng, llm, "Alice lives in Berlin.", NEW, claims_reply("Berlin"))
    paris_versions = [c.version_id for c in eng.timeline("Alice").entries if c.object == "Paris"]
    assert len(paris_versions) == 1
    result = diagnose(eng, "Paris", paris_versions, None)
    assert result.stage is Stage.FOUND
    assert result.claims_with_answer == 1
    assert result.retrieved_with_answer == 1
    assert result.source_has_answer


def test_retrieval_when_one_claim_superseded_and_another_active(eng, llm):
    observe(eng, llm, "Alice lives in Paris.", OLD, claims_reply("Paris"))
    observe(eng, llm, "Alice lives in Berlin.", NEW, claims_reply("Berlin"))
    observe(
        eng,
        llm,
        "Bob lives in Paris.",
        NEW,
        {
            "claims": [
                {
                    "subject": "Bob",
                    "subject_type": "person",
                    "predicate": "lives_in",
                    "object": "Paris",
                    "object_type": "place",
                    "temporal_anchor": None,
                    "confidence": 0.9,
                    "quote": "Bob lives in Paris.",
                }
            ]
        },
    )
    result = diagnose(eng, "Paris", [], None)
    assert result.stage is Stage.RETRIEVAL
    assert result.claims_with_answer == 2
    assert result.retrieved_with_answer == 0


def test_evidence_as_of_half_open_boundaries_and_empty_engine(eng, llm):
    match_paris = gold_matcher("Paris")
    match_berlin = gold_matcher("Berlin")
    assert match_paris is not None and match_berlin is not None
    empty = eng.evidence(match_paris)
    assert empty.claims == []
    assert empty.chunk_ids == []
    assert empty.current_ids == []

    observe(eng, llm, "Alice lives in Paris.", OLD, claims_reply("Paris"))
    observe(eng, llm, "Alice lives in Berlin.", NEW, claims_reply("Berlin"))

    at_old = eng.evidence(match_paris, as_of=OLD)
    assert at_old.current_ids == [at_old.claims[0].version_id]
    assert len(at_old.chunk_ids) == 1

    at_new_paris = eng.evidence(match_paris, as_of=NEW)
    at_new_berlin = eng.evidence(match_berlin, as_of=NEW)
    assert at_new_paris.current_ids == []
    assert at_new_berlin.current_ids == [at_new_berlin.claims[0].version_id]


def test_evidence_matches_subject_and_predicate_and_excludes_retracted_from_current(eng, llm):
    observe(eng, llm, "Alice lives in Paris.", OLD, claims_reply("Paris"))
    # Retract the claim via the store to verify non-active statuses are excluded from current_ids.
    claim = eng.current_state("Alice")[0]
    eng._store.revise_claim(claim.version_id, {"status": ClaimStatus.RETRACTED})
    match = gold_matcher("Alice lives_in")
    assert match is not None
    evidence = eng.evidence(match)
    assert len(evidence.claims) == 1
    assert evidence.current_ids == []
    evidence_as_of = eng.evidence(match, as_of=BETWEEN)
    assert len(evidence_as_of.claims) == 1
    assert evidence_as_of.current_ids == []
    assert diagnose(eng, "Paris", [], BETWEEN).stage is Stage.CONTRADICTION
