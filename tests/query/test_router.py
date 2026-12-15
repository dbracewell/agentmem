import json

import pytest

from agentmem.llm.base import LLMError, LLMReplyError
from agentmem.llm.fake import ScriptedLLM
from agentmem.models import QueryType
from agentmem.query.router import MAX_QUERY_CHARS, QueryRouter, classify_by_rules

EXAMPLES = {
    QueryType.FACTUAL: [
        "Who maintains the ingestion pipeline?",
        "Where does Ada work?",
        "What is the default embedding model?",
        "What’s Ada's current role?",
        "Which database does AgentMem use?",
        "What language is the daemon written in?",
        "Does Ada work at Initech?",
        "How many maintainers does the project have?",
        "Can you tell me who owns the parser?",
        "What is DuckDB used to store?",
        "What is a global variable?",
    ],
    QueryType.TEMPORAL: [
        "When did Ada join Initech?",
        "When was the store migrated?",
        "Where did Ada work in 2023?",
        "Who led the project before March 2024?",
        "What was the default model as of 2024-05-01?",
        "Show me the timeline for Ada's employer",
        "How has the schema changed over time?",
        "What changed since last week?",
        "Where did Ada previously work?",
        "Who used to own the parser?",
        "What is the history of the config format?",
        "Since January, which decisions were reversed?",
    ],
    QueryType.GLOBAL: [
        "Summarize my notes",
        "Give me an overview of the project",
        "What are the main themes in my research?",
        "What are the key open research topics?",
        "What recurring problems show up across all my projects?",
        "What is the big picture here?",
        "Can you summarise what I know about graph databases?",
    ],
}
INCONCLUSIVE = [
    "Ada Initech",
    "How do I configure the watcher?",
    "What should I do when the build fails?",
    "Why was DuckDB chosen?",
    "Summarize how the design changed since 2023",
]
AMBIGUOUS = INCONCLUSIVE[0]


@pytest.mark.parametrize(
    ("query", "expected"),
    [(query, expected) for expected, queries in EXAMPLES.items() for query in queries],
)
def test_rules_alone_classify_examples(query, expected):
    llm = ScriptedLLM()  # any call fails the test

    assert classify_by_rules(query) is expected
    assert QueryRouter().classify(query) is expected
    assert QueryRouter(llm).classify(query) is expected
    assert llm.calls == []


@pytest.mark.parametrize("query", INCONCLUSIVE)
def test_inconclusive_without_an_llm_is_hybrid(query):
    assert classify_by_rules(query) is None
    assert QueryRouter().classify(query) is QueryType.HYBRID


@pytest.mark.parametrize("label", ["factual", "temporal", "global"])
def test_llm_decides_when_rules_are_inconclusive(label):
    llm = ScriptedLLM({"query_type": label})

    assert QueryRouter(llm).classify(AMBIGUOUS) is QueryType(label)
    [call] = llm.calls
    assert json.dumps(AMBIGUOUS) in call.prompt
    assert call.schema["properties"]["query_type"]["enum"] == ["factual", "temporal", "global"]


def test_disabled_llm_is_not_consulted():
    llm = ScriptedLLM()

    assert QueryRouter(llm, llm_enabled=False).classify(AMBIGUOUS) is QueryType.HYBRID
    assert llm.calls == []


@pytest.mark.parametrize("query", ["", "  \n "])
def test_blank_query_is_hybrid_without_a_model_call(query):
    llm = ScriptedLLM()

    assert QueryRouter(llm).classify(query) is QueryType.HYBRID
    assert llm.calls == []


@pytest.mark.parametrize(
    "result",
    [
        LLMError("timeout"),
        LLMReplyError("not JSON"),
        "not json",
        "[1]",
        {},
        {"query_type": "banana"},
        {"query_type": "hybrid"},
        {"query_type": None},
        {"query_type": ["factual"]},
        {"label": "factual"},
    ],
)
def test_llm_error_or_invalid_label_is_hybrid(result):
    llm = ScriptedLLM(result)

    assert QueryRouter(llm).classify(AMBIGUOUS) is QueryType.HYBRID
    assert len(llm.calls) == 1


def test_long_query_is_cut_for_the_model():
    llm = ScriptedLLM({"query_type": "factual"})

    QueryRouter(llm).classify("x" * (MAX_QUERY_CHARS + 500))

    assert "x" * MAX_QUERY_CHARS in llm.prompts[0]
    assert "x" * (MAX_QUERY_CHARS + 1) not in llm.prompts[0]
