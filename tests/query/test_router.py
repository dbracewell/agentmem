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


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("  \tWHO  MAINTAINS\n THE PIPELINE?  ", QueryType.FACTUAL),
        ("Please, who maintains it?", QueryType.FACTUAL),
        ("Tell me where Ada works", QueryType.FACTUAL),
        ("Whose repo is this?", QueryType.FACTUAL),
        ("How much memory does it use?", QueryType.FACTUAL),
        ("  WHEN DID ADA JOIN? ", QueryType.TEMPORAL),
        ("What year did the release happen?", QueryType.TEMPORAL),
        ("How long ago did Ada leave?", QueryType.TEMPORAL),
        ("Did Ada use to work at Acme?", QueryType.TEMPORAL),
        ("How did the design evolve?", QueryType.TEMPORAL),
        ("What's changed in the API?", QueryType.TEMPORAL),
        ("  OVERVIEW OF THE PROJECT ", QueryType.GLOBAL),
        ("Give me a summary of the codebase", QueryType.GLOBAL),
        ("Give me a recap of our meetings", QueryType.GLOBAL),
        ("List everything in my notes", QueryType.GLOBAL),
    ],
)
def test_rules_normalize_whitespace_case_and_cover_rule_branches(query, expected):
    llm = ScriptedLLM()

    assert classify_by_rules(query) is expected
    assert QueryRouter(llm, llm_enabled=False).classify(query) is expected
    assert llm.calls == []


def test_llm_only_called_for_inconclusive_queries_in_mixed_sequence():
    llm = ScriptedLLM({"query_type": "temporal"}, {"query_type": "global"})
    router = QueryRouter(llm)

    results = [
        router.classify("Who maintains the ingestion pipeline?"),
        router.classify("Summarize how the design changed since 2023"),
        router.classify("When did Ada join Initech?"),
        router.classify("   "),
        router.classify("Why was DuckDB chosen?"),
        router.classify("Summarize my notes"),
    ]

    assert results == [
        QueryType.FACTUAL,
        QueryType.TEMPORAL,
        QueryType.TEMPORAL,
        QueryType.HYBRID,
        QueryType.GLOBAL,
        QueryType.GLOBAL,
    ]
    assert len(llm.calls) == 2
    assert json.dumps("Summarize how the design changed since 2023") in llm.calls[0].prompt
    assert json.dumps("Why was DuckDB chosen?") in llm.calls[1].prompt


def test_query_with_braces_is_safe_in_llm_prompt():
    query = 'check {query_type} and {0} with "quotes"\nand newline'
    llm = ScriptedLLM({"query_type": "factual"})

    assert QueryRouter(llm).classify(query) is QueryType.FACTUAL
    [call] = llm.calls
    assert json.dumps(query) in call.prompt


@pytest.mark.parametrize(
    "bad_label",
    ["FACTUAL", " factual ", "", 1, True, {"query_type": "factual"}],
)
def test_invalid_label_variants_return_hybrid_without_logging_model_output(bad_label, caplog):
    llm = ScriptedLLM({"query_type": bad_label})

    with caplog.at_level("WARNING", logger="agentmem.query.router"):
        result = QueryRouter(llm).classify(AMBIGUOUS)

    assert result is QueryType.HYBRID
    assert len(llm.calls) == 1
    assert "invalid label" in caplog.text
    if isinstance(bad_label, str) and bad_label.strip():
        assert bad_label not in caplog.text


def test_openai_compatible_client_errors_and_replies():
    import httpx

    from agentmem.config import ModelSettings
    from agentmem.llm.openai_compat import OpenAICompatibleClient

    responses = iter(
        [
            httpx.Response(
                200, json={"choices": [{"message": {"content": '{"query_type": "global"}'}}]}
            ),
            httpx.Response(
                200, json={"choices": [{"message": {"content": '{"query_type": "bogus"}'}}]}
            ),
            httpx.Response(500, text="server error"),
            httpx.ReadTimeout("timed out"),
        ]
    )

    def handler(request):
        item = next(responses)
        if isinstance(item, Exception):
            raise item
        return item

    with OpenAICompatibleClient(
        ModelSettings(), env={}, transport=httpx.MockTransport(handler)
    ) as client:
        router = QueryRouter(client)
        assert router.classify(AMBIGUOUS) is QueryType.GLOBAL
        assert router.classify(AMBIGUOUS) is QueryType.HYBRID
        assert router.classify(AMBIGUOUS) is QueryType.HYBRID
        assert router.classify(AMBIGUOUS) is QueryType.HYBRID
