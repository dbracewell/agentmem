"""``MemoryEngine.answer``: the two-pass source fallback of ADR-0012 §1."""

import pytest

from agentmem.config import Settings
from agentmem.engine import MemoryEngine
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.routing import ModelRouter, TaskClass
from agentmem.query.synthesis import AnswerSynthesizer

MATCHING = "Alice lives_in Paris"  # the claim statement itself: cosine 1 with HashingEmbedder
UNRELATED = "Alice Paris weather forecast tomorrow morning"  # retrieves the claim, scores low
SOURCES = "Source passages"


def claims():
    return {
        "claims": [
            {
                "subject": "Alice",
                "subject_type": "person",
                "predicate": "lives_in",
                "object": "Paris",
                "object_type": "place",
                "temporal_anchor": None,
                "confidence": 0.9,
                "quote": "Alice lives in Paris.",
            }
        ]
    }


def reply(text="Paris", *, answerable=True, claim_ids=(), passage_ids=()):
    return {
        "answer": text,
        "claim_ids": list(claim_ids),
        "answerable": answerable,
        "passage_ids": list(passage_ids),
    }


def open_engine(hashing_embedder, mode, synthesis):
    extraction = ScriptedLLM(claims(), model_id="extract")
    router = ModelRouter(small={task: extraction for task in TaskClass})
    settings = Settings(db_path=":memory:", ablation={"source_fallback": mode})
    engine = MemoryEngine.open(
        settings, embedder=hashing_embedder, router=router, synthesis_llm=synthesis
    )
    engine.add_observation("Alice lives in Paris.", source="notes/alice.md")
    return engine


@pytest.mark.parametrize("mode", ["off", "always", "auto"])
def test_search_with_a_synthesis_model_gives_an_answer_in_every_mode(hashing_embedder, mode):
    llm = ScriptedLLM(reply(), reply())
    with open_engine(hashing_embedder, mode, llm) as engine:
        result = engine.search(MATCHING)
    assert result.answer == "Paris"


def test_off_makes_one_call_and_shows_no_passages(hashing_embedder):
    llm = ScriptedLLM(reply(answerable=False))
    with open_engine(hashing_embedder, "off", llm) as engine:
        result = engine.answer(UNRELATED)
    assert len(llm.calls) == 1
    assert SOURCES not in llm.prompts[0]
    assert result.source_fallback is False
    assert result.cited_passages == []


def test_off_without_claims_makes_no_call(hashing_embedder):
    llm = ScriptedLLM()
    with MemoryEngine.open(
        Settings(db_path=":memory:", ablation={"source_fallback": "off"}),
        embedder=hashing_embedder,
        synthesis_llm=llm,
    ) as engine:
        result = engine.answer("anything")
    assert llm.calls == []
    assert result.answer is None


def test_always_makes_one_call_with_passages(hashing_embedder):
    llm = ScriptedLLM(reply())
    with open_engine(hashing_embedder, "always", llm) as engine:
        result = engine.answer(MATCHING)
    assert len(llm.calls) == 1
    assert SOURCES in llm.prompts[0]
    assert "notes/alice.md" in llm.prompts[0]
    assert result.source_fallback is True


def test_auto_with_a_matching_claim_and_answerable_makes_one_call(hashing_embedder):
    llm = ScriptedLLM(reply(answerable=True))
    with open_engine(hashing_embedder, "auto", llm) as engine:
        result = engine.answer(MATCHING)
    assert len(llm.calls) == 1
    assert SOURCES not in llm.prompts[0]
    assert result.source_fallback is False
    assert result.best_claim_score == pytest.approx(1.0)


def test_auto_with_a_low_score_skips_the_first_call_and_adds_passages(hashing_embedder):
    llm = ScriptedLLM(reply())
    with open_engine(hashing_embedder, "auto", llm) as engine:
        result = engine.answer(UNRELATED)
    assert len(llm.calls) == 1
    assert SOURCES in llm.prompts[0]
    assert result.source_fallback is True
    assert result.best_claim_score is not None
    assert result.best_claim_score < 0.6


def test_auto_with_answerable_false_makes_a_second_call_with_passages(hashing_embedder):
    llm = ScriptedLLM(reply("no", answerable=False), reply("Paris"))
    with open_engine(hashing_embedder, "auto", llm) as engine:
        result = engine.answer(MATCHING)
    assert len(llm.calls) == 2
    assert SOURCES not in llm.prompts[0]
    assert SOURCES in llm.prompts[1]
    assert result.answer == "Paris"
    assert result.source_fallback is True


def test_a_failed_second_call_keeps_the_first_answer(hashing_embedder):
    llm = ScriptedLLM(reply("not sure", answerable=False), "not json")
    with open_engine(hashing_embedder, "auto", llm) as engine:
        result = engine.answer(MATCHING)
    assert result.answer == "not sure"
    assert result.source_fallback is False


def test_cited_passages_carry_their_path_and_invented_ids_are_dropped(hashing_embedder):
    llm = ScriptedLLM()
    with open_engine(hashing_embedder, "always", llm) as engine:
        vector = [float(x) for x in hashing_embedder.embed([MATCHING])[0]]
        shown = engine._fallback.passages(MATCHING, vector, [])
        llm.queue(reply("Paris", passage_ids=[shown[0].chunk_id, "invented"]))
        result = engine.answer(MATCHING)
    assert [p.path for p in result.cited_passages] == ["notes/alice.md"]


def test_a_synthesizer_argument_replaces_the_engines_own(hashing_embedder):
    own = ScriptedLLM()
    other = ScriptedLLM(reply("Paris"))
    with open_engine(hashing_embedder, "off", own) as engine:
        result = engine.answer(MATCHING, synthesizer=AnswerSynthesizer(other))
    assert own.calls == []
    assert len(other.calls) == 1
    assert result.answer == "Paris"


def test_answer_without_any_synthesizer_has_no_answer(hashing_embedder):
    with MemoryEngine.open(Settings(db_path=":memory:"), embedder=hashing_embedder) as engine:
        result = engine.answer("anything")
    assert result.answer is None
    assert result.source_fallback is False


def test_answer_validates_like_search(hashing_embedder):
    with MemoryEngine.open(Settings(db_path=":memory:"), embedder=hashing_embedder) as engine:
        with pytest.raises(ValueError):
            engine.answer("q", k=0)


def test_auto_with_no_claims_calls_once_with_passages(hashing_embedder):
    extraction = ScriptedLLM({"claims": []}, model_id="extract")
    router = ModelRouter(small={task: extraction for task in TaskClass})
    synthesis = ScriptedLLM(reply("Port is 9200."))
    settings = Settings(db_path=":memory:", ablation={"source_fallback": "auto"})
    with MemoryEngine.open(
        settings, embedder=hashing_embedder, router=router, synthesis_llm=synthesis
    ) as engine:
        engine.add_observation(
            "DEFAULT_PORT = 9200",
            source="repo/serve.py",
            metadata={"path": "repo/serve.py"},
        )
        result = engine.answer("What is the default port?")
    assert len(synthesis.calls) == 1
    assert SOURCES in synthesis.prompts[0]
    assert "repo/serve.py" in synthesis.prompts[0]
    assert result.source_fallback is True
    assert result.best_claim_score is None
    assert result.answer == "Port is 9200."


def test_auto_keeps_first_answer_when_no_passages_exist(hashing_embedder, monkeypatch):
    llm = ScriptedLLM(reply("unsure", answerable=False))
    with open_engine(hashing_embedder, "auto", llm) as engine:
        monkeypatch.setattr(engine._fallback, "passages", lambda *args, **kwargs: [])
        result = engine.answer(MATCHING)
    assert len(llm.calls) == 1
    assert result.answer == "unsure"
    assert result.source_fallback is False


def test_auto_respects_as_of_for_source_passages(hashing_embedder):
    from datetime import UTC, datetime

    t_old = datetime(2025, 1, 1, tzinfo=UTC)
    t_mid = datetime(2025, 3, 1, tzinfo=UTC)
    t_new = datetime(2025, 6, 1, tzinfo=UTC)
    extraction = ScriptedLLM({"claims": []}, {"claims": []}, model_id="extract")
    router = ModelRouter(small={task: extraction for task in TaskClass})
    synthesis = ScriptedLLM(reply("8710"))
    settings = Settings(db_path=":memory:", ablation={"source_fallback": "auto"})
    with MemoryEngine.open(
        settings, embedder=hashing_embedder, router=router, synthesis_llm=synthesis
    ) as engine:
        engine.add_observation(
            "DEFAULT_PORT = 8710",
            source="repo/serve.py",
            observed_at=t_old,
            metadata={"path": "repo/serve.py"},
        )
        engine.add_observation(
            "DEFAULT_PORT = 9200",
            source="repo/serve.py",
            observed_at=t_new,
            metadata={"path": "repo/serve.py"},
        )
        result = engine.answer("What is the default port?", as_of=t_mid)
    assert len(synthesis.calls) == 1
    assert "8710" in synthesis.prompts[0]
    assert "9200" not in synthesis.prompts[0]
    assert result.source_fallback is True
