"""Gold-answer matching and miss diagnosis on a small in-memory engine."""

from datetime import UTC, datetime

import pytest

from agentmem.config import Settings
from agentmem.engine import MemoryEngine
from agentmem.eval.diagnosis import Stage, diagnose, gold_matcher
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.routing import ModelRouter, TaskClass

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
    assert gold_matcher("one two three four five six seven eight nine") is None
    assert gold_matcher("one two three four five six seven eight") is not None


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
