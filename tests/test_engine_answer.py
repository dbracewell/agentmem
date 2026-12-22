"""``MemoryEngine.answer``: the two-pass source fallback of ADR-0012 §1."""

import pytest

from agentmem.config import Settings
from agentmem.engine import MemoryEngine
from agentmem.llm.base import LLMError, LLMTokenLimitError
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


@pytest.mark.parametrize(
    ("mode", "replies", "failed"),
    [
        ("off", ["not json"], True),
        ("off", [{"claim_ids": []}], True),
        ("off", [reply()], False),
        ("always", ["not json"], True),
        ("auto", ["not json"], True),
        ("auto", [reply(answerable=False), "not json"], True),
        ("auto", [reply(answerable=False), reply()], False),
    ],
)
def test_synthesis_failed_marks_a_failed_or_unusable_call(hashing_embedder, mode, replies, failed):
    llm = ScriptedLLM(*replies)
    with open_engine(hashing_embedder, mode, llm) as engine:
        result = engine.answer(MATCHING)
    assert result.synthesis_failed is failed


def test_synthesis_did_not_fail_without_evidence(hashing_embedder):
    llm = ScriptedLLM()
    with MemoryEngine.open(
        Settings(db_path=":memory:"), embedder=hashing_embedder, synthesis_llm=llm
    ) as engine:
        result = engine.answer("anything")
    assert llm.calls == []
    assert result.synthesis_failed is False


def test_a_fact_in_the_first_piece_of_a_long_input_can_be_cited(hashing_embedder):
    llm = ScriptedLLM()
    with MemoryEngine.open(
        Settings(db_path=":memory:"), embedder=hashing_embedder, synthesis_llm=llm
    ) as engine:
        for text in ("DEFAULT_PORT = 9200", "Unrelated closing remarks."):
            engine.add_observation(text, source="chat/1", metadata={"version": "chat/1@t1"})
        vector = [float(x) for x in hashing_embedder.embed(["DEFAULT_PORT"])[0]]
        shown = engine._fallback.passages("DEFAULT_PORT", vector, [])
        first = next(p for p in shown if "9200" in p.text)
        llm.queue(reply("9200", passage_ids=[first.chunk_id]))
        result = engine.answer("DEFAULT_PORT")
    assert [p.text for p in result.cited_passages] == ["DEFAULT_PORT = 9200"]


@pytest.mark.parametrize(("limit", "calls"), [(None, 2), (150, 1)])
def test_auto_skips_the_second_call_when_no_passage_fits_the_budget(hashing_embedder, limit, calls):
    llm = ScriptedLLM(reply("unsure", answerable=False), reply("Paris"))
    with open_engine(hashing_embedder, "auto", llm) as engine:
        engine.settings.query.context_max_chars = limit
        result = engine.answer(MATCHING)
    assert len(llm.calls) == calls
    assert result.source_fallback is (calls == 2)
    assert result.synthesis_failed is False


def test_passage_max_chars_is_forwarded_from_settings(hashing_embedder):
    llm = ScriptedLLM(reply("ok"))
    settings = Settings(
        db_path=":memory:",
        ablation={"source_fallback": "always"},
        query={"passage_max_chars": 200},
    )
    with MemoryEngine.open(settings, embedder=hashing_embedder, synthesis_llm=llm) as engine:
        engine.add_observation("z" * 1000, source="notes/long.txt")
        engine.answer("zzz")
    assert len(llm.calls) == 1
    assert llm.prompts[0].count("z" * 200) == 1
    assert "z" * 201 not in llm.prompts[0]


@pytest.mark.parametrize("mode", ["off", "always", "auto"])
def test_context_max_chars_nothing_fits_is_not_a_failure(hashing_embedder, mode):
    llm = ScriptedLLM()
    with open_engine(hashing_embedder, mode, llm) as engine:
        engine.settings.query.context_max_chars = 10
        result = engine.answer(MATCHING)
    assert llm.calls == []
    assert result.answer is None
    assert result.synthesis_failed is False


@pytest.mark.parametrize("error", [LLMError("boom"), LLMTokenLimitError("cut")])
def test_synthesis_failed_on_llm_errors(hashing_embedder, error):
    llm = ScriptedLLM(error)
    with open_engine(hashing_embedder, "off", llm) as engine:
        result = engine.answer(MATCHING)
    assert result.answer is None
    assert result.synthesis_failed is True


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
