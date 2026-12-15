import asyncio
from datetime import UTC, datetime
from typing import Any

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from agentmem.mcp_server import build_server


def call(server: Any, name: str, args: dict[str, Any]) -> dict[str, Any]:
    async def go() -> Any:
        return await server.call_tool(name, args)

    result = asyncio.run(go())
    if isinstance(result, tuple):  # (content, structured)
        result = result[1]
    assert isinstance(result, dict)
    return result


def test_search_memory_shape(stub) -> None:
    out = call(build_server(stub), "search_memory", {"query": "Ada", "k": 3, "as_of": "2024-06-01"})
    assert out["query_type"] == "hybrid"
    claim = out["claims"][0]
    assert set(claim) == {
        "claim_id",
        "subject",
        "predicate",
        "object",
        "valid_from",
        "valid_to",
        "confidence",
        "provenance",
    }
    assert claim["provenance"] == [
        {"path": "a.md", "chunk_id": "chk_1", "quote": "Ada works at Acme"}
    ]
    assert out["entities"][0]["name"] == "Ada"
    assert out["snippets"] == [{"path": "a.md", "text": "Ada works at Acme", "score": 0.5}]
    _, args, kwargs = stub.calls[0]
    assert args == ("Ada",) and kwargs["k"] == 3
    assert kwargs["as_of"] == datetime(2024, 6, 1, tzinfo=UTC)


def test_add_observation_shape(stub) -> None:
    out = call(
        build_server(stub),
        "add_observation",
        {"text": "Ada left Acme", "observed_at": "2024-05-01T10:00:00Z", "source": "chat"},
    )
    assert out == {
        "observation_id": "obs_1",
        "claims_added": 2,
        "claims_superseded": 1,
        "entities_created": 1,
    }
    assert stub.calls[0][2] == {
        "source": "chat",
        "observed_at": datetime(2024, 5, 1, 10, tzinfo=UTC),
    }


def test_inspect_timeline_shape(stub) -> None:
    out = call(build_server(stub), "inspect_timeline", {"subject": "Ada", "predicate": "works_at"})
    assert out["subject"] == "Ada" and out["canonical_name"] == "Ada" and out["aliases"] == ["A."]
    entry = out["entries"][0]
    assert set(entry) == {
        "claim_id",
        "predicate",
        "object",
        "valid_from",
        "valid_to",
        "tx_from",
        "status",
        "superseded_by",
    }
    assert entry["status"] == "superseded" and entry["superseded_by"] == "clm_2"
    assert stub.calls[0][1] == ("Ada", "works_at")


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("search_memory", {"query": ""}),
        ("search_memory", {"query": "x" * 2001}),
        ("search_memory", {"query": "x", "k": 0}),
        ("search_memory", {"query": "x", "k": 101}),
        ("search_memory", {"query": "x", "as_of": "not a date"}),
        ("search_memory", {"query": "x", "as_of": "2024-13-45"}),
        ("add_observation", {"text": ""}),
        ("add_observation", {"text": "x" * 51}),
        ("add_observation", {"text": "x", "observed_at": "yesterday"}),
        ("add_observation", {"text": "x", "source": "s" * 201}),
        ("inspect_timeline", {"subject": ""}),
        ("inspect_timeline", {"subject": "s" * 501}),
        ("search_memory", {"query": 5}),
        ("search_memory", {}),
    ],
)
def test_invalid_input_never_reaches_engine(stub, tool, args) -> None:
    server = build_server(stub, max_observation_chars=50)
    with pytest.raises(ToolError):
        call(server, tool, args)
    assert stub.calls == []


def test_engine_error_is_a_tool_error_and_server_keeps_serving(stub) -> None:
    server = build_server(stub)
    stub.error = RuntimeError("secret internal detail")
    with pytest.raises(ToolError) as info:
        call(server, "search_memory", {"query": "Ada"})
    assert "secret internal detail" not in str(info.value)
    stub.error = None
    assert call(server, "search_memory", {"query": "Ada"})["claims"]


def test_date_only_and_naive_dates_are_utc(stub) -> None:
    call(build_server(stub), "search_memory", {"query": "x", "as_of": "2024-02-03T04:05:06"})
    assert stub.calls[0][2]["as_of"] == datetime(2024, 2, 3, 4, 5, 6, tzinfo=UTC)
