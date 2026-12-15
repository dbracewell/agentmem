from datetime import UTC, datetime

import pytest

from agentmem.embed.hashing import HashingEmbedder
from agentmem.eval.baselines.base import MemorySystem
from agentmem.eval.baselines.vector_rag import VectorRAG
from agentmem.eval.types import BenchInput
from agentmem.llm.fake import ScriptedLLM


def _input(text, day):
    return BenchInput(text=text, at=datetime(2025, 1, day, tzinfo=UTC))


def _rag(llm=None):
    return VectorRAG(HashingEmbedder(), llm or ScriptedLLM(), top_k=2, candidates=4)


def test_vector_rag_is_a_memory_system():
    system: MemorySystem = _rag()
    assert hasattr(system, "reset")


def test_retrieve_ranks_relevant_text_first_and_respects_as_of():
    rag = _rag()
    rag.ingest(
        [
            _input("Ada lives in Paris", 1),
            _input("Bob likes quantum physics", 2),
            _input("Ada lives in Rome", 10),
        ]
    )
    best = rag.retrieve("Where does Ada live?")
    assert best[0].text.startswith("Ada lives")
    past = rag.retrieve("Where does Ada live?", as_of=datetime(2025, 1, 5, tzinfo=UTC))
    assert all(p.at <= datetime(2025, 1, 5, tzinfo=UTC) for p in past)
    assert "Ada lives in Rome" not in [p.text for p in past]


def test_answer_without_memory_does_not_call_the_model_and_reset_clears():
    llm = ScriptedLLM()
    rag = _rag(llm)
    rag.ingest([_input("Ada lives in Paris", 1)])
    rag.reset()
    rag.answer("Where does Ada live?")
    assert llm.calls == []


def test_answer_uses_the_model_reply():
    llm = ScriptedLLM("Paris")
    rag = _rag(llm)
    rag.ingest([_input("Ada lives in Paris", 1)])
    assert rag.answer("Where does Ada live?") == "Paris"
    assert "Ada lives in Paris" in llm.prompts[0]


@pytest.mark.parametrize("kwargs", [{"top_k": 0}, {"top_k": 5, "candidates": 2}])
def test_invalid_retrieval_parameters_are_rejected(kwargs):
    with pytest.raises(ValueError):
        VectorRAG(HashingEmbedder(), ScriptedLLM(), **kwargs)
