import pytest

from agentmem.llm.base import LLMError
from agentmem.llm.fake import ScriptedLLM
from agentmem.models import QueryType
from agentmem.query.router import QueryRouter, classify_by_rules


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Where did Ada work in 2023?", QueryType.TEMPORAL),
        ("Summarize everything about the project overall", QueryType.GLOBAL),
        ("Who is Ada?", QueryType.FACTUAL),
        ("zzz", None),
    ],
)
def test_classify_by_rules(query, expected):
    assert classify_by_rules(query) == expected


def test_router_uses_rules_before_the_model():
    llm = ScriptedLLM()
    assert QueryRouter(llm).classify("Who is Ada?") == QueryType.FACTUAL
    assert llm.calls == []


def test_router_asks_the_model_when_rules_are_inconclusive():
    llm = ScriptedLLM({"query_type": "global"})
    assert QueryRouter(llm).classify("zzz") == QueryType.GLOBAL
    assert len(llm.calls) == 1


def test_router_falls_back_to_hybrid():
    assert QueryRouter().classify("zzz") == QueryType.HYBRID
    assert QueryRouter(ScriptedLLM(), llm_enabled=False).classify("zzz") == QueryType.HYBRID
    assert QueryRouter(ScriptedLLM(LLMError("down"))).classify("zzz") == QueryType.HYBRID
    assert QueryRouter(ScriptedLLM({"query_type": "bogus"})).classify("zzz") == QueryType.HYBRID
    assert QueryRouter(ScriptedLLM()).classify("   ") == QueryType.HYBRID
