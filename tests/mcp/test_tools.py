import asyncio
import threading
import typing
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from agentmem import mcp_server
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
    assert set(out) == {"query_type", "claims", "entities", "snippets"}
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
    assert claim["valid_from"] == "2024-01-01T00:00:00+00:00"
    assert claim["valid_to"] is None
    assert claim["provenance"] == [
        {"path": "a.md", "chunk_id": "chk_1", "quote": "Ada works at Acme"}
    ]
    assert out["entities"] == [
        {"entity_id": "ent_1", "name": "Ada", "type": "person", "aliases": ["A."]}
    ]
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
    assert set(out) == {"subject", "canonical_name", "aliases", "entries"}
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
    assert entry["valid_from"] == "2024-01-01T00:00:00+00:00"
    assert entry["valid_to"] == "2024-01-01T00:00:00+00:00"
    assert entry["tx_from"] == "2024-01-01T00:00:00+00:00"
    assert entry["status"] == "superseded" and entry["superseded_by"] == "clm_2"
    assert stub.calls[0][1] == ("Ada", "works_at")


def test_tool_defaults(stub) -> None:
    server = build_server(stub)
    call(server, "search_memory", {"query": "Ada"})
    call(server, "add_observation", {"text": "Ada moved to Paris"})
    call(server, "inspect_timeline", {"subject": "Ada"})
    assert stub.calls == [
        ("search", ("Ada",), {"k": 10, "as_of": None}),
        ("add_observation", ("Ada moved to Paris",), {"source": "agent", "observed_at": None}),
        ("timeline", ("Ada", None), {}),
    ]


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("search_memory", {"query": ""}),
        ("search_memory", {"query": "   "}),
        ("search_memory", {"query": "x" * 2001}),
        ("search_memory", {"query": "x", "k": 0}),
        ("search_memory", {"query": "x", "k": -1}),
        ("search_memory", {"query": "x", "k": 101}),
        ("search_memory", {"query": "x", "k": 3.5}),
        ("search_memory", {"query": "x", "as_of": "not a date"}),
        ("search_memory", {"query": "x", "as_of": "2024-13-45"}),
        ("search_memory", {"query": "x", "as_of": "2024-02-30"}),
        ("search_memory", {"query": "x", "as_of": ""}),
        ("search_memory", {"query": "x", "as_of": "   "}),
        ("add_observation", {"text": ""}),
        ("add_observation", {"text": "   "}),
        ("add_observation", {"text": "x" * 51}),
        ("add_observation", {"text": "x", "observed_at": "yesterday"}),
        ("add_observation", {"text": "x", "observed_at": "2024-02-30"}),
        ("add_observation", {"text": "x", "observed_at": ""}),
        ("add_observation", {"text": "x", "source": ""}),
        ("add_observation", {"text": "x", "source": "   "}),
        ("add_observation", {"text": "x", "source": "s" * 201}),
        ("add_observation", {"text": 123}),
        ("add_observation", {}),
        ("inspect_timeline", {"subject": ""}),
        ("inspect_timeline", {"subject": "   "}),
        ("inspect_timeline", {"subject": "s" * 501}),
        ("inspect_timeline", {"subject": "Ada", "predicate": ""}),
        ("inspect_timeline", {"subject": "Ada", "predicate": "   "}),
        ("inspect_timeline", {"subject": "Ada", "predicate": "p" * 501}),
        ("inspect_timeline", {"subject": 123}),
        ("inspect_timeline", {}),
        ("search_memory", {"query": 5}),
        ("search_memory", {}),
    ],
)
def test_invalid_input_never_reaches_engine(stub, tool, args) -> None:
    server = build_server(stub, max_observation_chars=50)
    with pytest.raises(ToolError):
        call(server, tool, args)
    assert stub.calls == []


def test_default_max_observation_chars_cap(stub) -> None:
    server = build_server(stub)
    with pytest.raises(ToolError):
        call(server, "add_observation", {"text": "x" * 20_001})
    assert stub.calls == []
    call(server, "add_observation", {"text": "x" * 20_000})
    assert len(stub.calls) == 1


def test_max_length_and_k_boundaries_accepted(stub) -> None:
    server = build_server(stub)
    call(server, "search_memory", {"query": "q" * 2000, "k": 1})
    call(server, "search_memory", {"query": "q", "k": 100})
    call(server, "add_observation", {"text": "t", "source": "s" * 200})
    call(server, "inspect_timeline", {"subject": "a" * 500, "predicate": "p" * 500})
    assert len(stub.calls) == 4


@pytest.mark.parametrize(
    ("tool", "args", "exc"),
    [
        ("search_memory", {"query": "Ada"}, RuntimeError("secret internal detail")),
        ("add_observation", {"text": "Ada moved"}, ValueError("secret internal detail")),
        ("inspect_timeline", {"subject": "Ada"}, OSError("secret internal detail")),
    ],
)
def test_engine_error_is_a_tool_error_and_server_keeps_serving(stub, tool, args, exc) -> None:
    server = build_server(stub)
    stub.error = exc
    with pytest.raises(ToolError) as info:
        call(server, tool, args)
    assert "secret internal detail" not in str(info.value)
    assert type(exc).__name__ in str(info.value)
    stub.error = None
    assert call(server, tool, args)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2024-06-01", datetime(2024, 6, 1, tzinfo=UTC)),
        ("2024-02-03T04:05:06", datetime(2024, 2, 3, 4, 5, 6, tzinfo=UTC)),
        ("2024-05-01T10:00:00z", datetime(2024, 5, 1, 10, tzinfo=UTC)),
        (
            "2024-06-01T12:00:00+02:00",
            datetime(2024, 6, 1, 12, tzinfo=timezone(timedelta(hours=2))),
        ),
    ],
)
def test_iso_dates_parsed_for_search_and_observation(stub, raw: str, expected: datetime) -> None:
    server = build_server(stub)
    call(server, "search_memory", {"query": "x", "as_of": raw})
    call(server, "add_observation", {"text": "x", "observed_at": raw})
    as_of = stub.calls[0][2]["as_of"]
    observed_at = stub.calls[1][2]["observed_at"]
    assert as_of == expected and as_of.tzinfo is not None
    assert observed_at == expected and observed_at.tzinfo is not None


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("search_memory", {"query": "a\x00b"}),
        ("add_observation", {"text": "a\x00b"}),
        ("add_observation", {"text": "ok", "source": "a\x00b"}),
        ("inspect_timeline", {"subject": "a\x00b"}),
        ("inspect_timeline", {"subject": "a", "predicate": "p\x00"}),
        ("search_memory", {"query": "x", "as_of": "2024-01-01\x00"}),
        ("add_observation", {"text": "ok", "source": "a\nb"}),
        ("add_observation", {"text": "ok", "source": "a\x1b[31m"}),
        ("inspect_timeline", {"subject": "a\nb"}),
        ("inspect_timeline", {"subject": "a", "predicate": "p\x1bq"}),
        ("inspect_timeline", {"subject": "a\n"}),
        ("search_memory", {"query": " " * 2000 + "q"}),
        ("add_observation", {"text": "ok", "source": " " * 200 + "s"}),
        ("inspect_timeline", {"subject": "a" + " " * 500}),
        ("add_observation", {"text": "x" + " " * 60}),
    ],
)
def test_control_chars_and_raw_length_rejected(stub, tool, args) -> None:
    server = build_server(stub, max_observation_chars=50)
    with pytest.raises(ToolError):
        call(server, tool, args)
    assert stub.calls == []


def test_multiline_query_and_text_still_allowed(stub) -> None:
    server = build_server(stub)
    call(server, "search_memory", {"query": "a\nb"})
    call(server, "add_observation", {"text": "line1\nline2"})
    assert len(stub.calls) == 2


def test_datetimes_reach_engine_as_utc(stub) -> None:
    server = build_server(stub)
    call(server, "search_memory", {"query": "x", "as_of": "2024-06-01T12:00:00+02:00"})
    call(server, "add_observation", {"text": "x", "observed_at": "2024-06-01T12:00:00"})
    as_of = stub.calls[0][2]["as_of"]
    observed_at = stub.calls[1][2]["observed_at"]
    assert as_of.utcoffset() == timedelta(0) and as_of.hour == 10
    assert observed_at.utcoffset() == timedelta(0) and observed_at.hour == 12


def test_parse_iso_normalizes_datetime_objects() -> None:
    aware = datetime(2024, 6, 1, 12, tzinfo=timezone(timedelta(hours=2)))
    out = mcp_server._parse_iso(aware)
    assert isinstance(out, datetime) and out.hour == 10 and out.tzinfo is UTC
    naive = mcp_server._parse_iso(datetime(2024, 6, 1, 12))
    assert isinstance(naive, datetime) and naive.hour == 12 and naive.tzinfo is UTC


@pytest.mark.parametrize("bad", [0, -1])
def test_build_server_rejects_non_positive_max_observation_chars(stub, bad) -> None:
    with pytest.raises(ValueError):
        build_server(stub, max_observation_chars=bad)


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        # Tester: NUL in every remaining string argument and more control chars.
        ("add_observation", {"text": "ok", "observed_at": "2024-01-01T00:00:00\x00"}),
        ("add_observation", {"text": "ok", "source": "src\t"}),
        ("add_observation", {"text": "ok", "source": "src\r\n"}),
        ("inspect_timeline", {"subject": "a\tb"}),
        ("inspect_timeline", {"subject": "a", "predicate": "p\t"}),
        ("inspect_timeline", {"subject": "a\x0c"}),
        # Tester: raw whitespace padding past the cap for every capped string field.
        ("inspect_timeline", {"subject": "a", "predicate": "p" + " " * 500}),
        ("search_memory", {"query": "\t" * 2000 + "q"}),
    ],
)
def test_more_control_chars_and_raw_padding_rejected(stub, tool, args) -> None:
    server = build_server(stub, max_observation_chars=50)
    with pytest.raises(ToolError):
        call(server, tool, args)
    assert stub.calls == []


def test_engine_calls_run_off_event_loop_thread(stub) -> None:
    seen_threads: list[int] = []
    loop_thread: list[int] = []

    class ThreadRecordingEngine:
        def search(self, query: str, *, k: int = 10, as_of: datetime | None = None):
            seen_threads.append(threading.get_ident())
            return stub.search(query, k=k, as_of=as_of)

        def add_observation(
            self, text: str, *, source: str = "agent", observed_at: datetime | None = None
        ):
            seen_threads.append(threading.get_ident())
            return stub.add_observation(text, source=source, observed_at=observed_at)

        def timeline(self, subject: str, predicate: str | None = None):
            seen_threads.append(threading.get_ident())
            return stub.timeline(subject, predicate)

    server = build_server(ThreadRecordingEngine())

    async def go() -> None:
        loop_thread.append(threading.get_ident())
        await server.call_tool("search_memory", {"query": "Ada"})
        await server.call_tool("add_observation", {"text": "Ada"})
        await server.call_tool("inspect_timeline", {"subject": "Ada"})

    asyncio.run(go())
    assert len(seen_threads) == 3
    assert all(tid != loop_thread[0] for tid in seen_threads)


def test_main_configures_logging_runs_stdio_and_closes_engine(monkeypatch) -> None:
    events: list[Any] = []

    class FakeSettings:
        max_observation_chars = 1234

    class FakeEngine:
        settings = FakeSettings()

        def close(self) -> None:
            events.append("close")

    class FakeServer:
        def run(self, transport: str) -> None:
            events.append(("run", transport))
            raise RuntimeError("stop")

    monkeypatch.setattr(mcp_server, "configure_logging", lambda: events.append("log"))
    monkeypatch.setattr("agentmem.config.load_settings", lambda: FakeSettings())
    monkeypatch.setattr("agentmem.cli._open_engine", lambda settings: FakeEngine())

    def fake_build(engine: Any, *, max_observation_chars: int) -> FakeServer:
        events.append(("build", max_observation_chars))
        return FakeServer()

    monkeypatch.setattr(mcp_server, "build_server", fake_build)

    with pytest.raises(RuntimeError, match="stop"):
        mcp_server.main()

    assert events == ["log", ("build", 1234), ("run", "stdio"), "close"]


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("add_observation", {"text": "x", "observed_at": "0001-01-01T00:00:00+14:00"}),
        ("search_memory", {"query": "x", "as_of": "0001-01-01T00:00:00+14:00"}),
        ("add_observation", {"text": "x", "observed_at": "9999-12-31T23:59:59-14:00"}),
        ("search_memory", {"query": "x", "as_of": "9999-12-31T23:59:59-14:00"}),
        ("add_observation", {"text": "bad \ud800 text"}),
        ("add_observation", {"text": "ok", "source": "s\ud800"}),
        ("add_observation", {"text": "ok", "observed_at": "2024-01-01\ud800"}),
        ("search_memory", {"query": "bad \udfff"}),
        ("search_memory", {"query": "ok", "as_of": "2024-01-01\udfff"}),
        ("inspect_timeline", {"subject": "a\ud800"}),
        ("inspect_timeline", {"subject": "a", "predicate": "p\ud800"}),
    ],
)
def test_extreme_dates_and_lone_surrogates_are_invalid_input(stub, tool, args) -> None:
    server = build_server(stub)
    with pytest.raises(ToolError, match="invalid input"):
        call(server, tool, args)
    assert stub.calls == []


@pytest.mark.parametrize(
    "extreme",
    [
        datetime(1, 1, 1, 0, 0, tzinfo=timezone(timedelta(hours=14))),
        datetime(9999, 12, 31, 23, 59, 59, tzinfo=timezone(timedelta(hours=-14))),
    ],
)
def test_parse_iso_rejects_overflowing_datetime_objects(extreme: datetime) -> None:
    with pytest.raises(ValueError, match="date is out of range"):
        mcp_server._parse_iso(extreme)


def _leaf_types(annotation: object) -> set[object]:
    args = typing.get_args(annotation)
    if typing.get_origin(annotation) is None or not args:
        return {annotation}
    leaves: set[object] = set()
    for arg in args:
        leaves |= _leaf_types(arg)
    return leaves


def _all_input_models() -> list[type[mcp_server._Input]]:
    found: list[type[mcp_server._Input]] = []
    pending = list(mcp_server._Input.__subclasses__())
    while pending:
        model = pending.pop()
        if model not in found:
            found.append(model)
            pending.extend(model.__subclasses__())
    return found


def test_every_input_model_subclass_caps_str_fields() -> None:
    models = _all_input_models()
    assert {mcp_server.SearchInput, mcp_server.ObservationInput, mcp_server.TimelineInput} <= set(
        models
    )
    for model in models:
        for name, info in model.model_fields.items():
            leaves = _leaf_types(info.annotation)
            # Date fields accept raw strings over MCP, so they need a raw cap too.
            if str not in leaves and datetime not in leaves:
                continue
            assert model._caps.get(name, 0) > 0, f"{model.__name__}.{name} has no raw _caps entry"
            if str in leaves:
                caps = [m.max_length for m in info.metadata if hasattr(m, "max_length")]
                assert caps and caps[0], f"{model.__name__}.{name} has no max_length"


def test_oversized_string_is_rejected_before_encode_or_nul_scan() -> None:
    class Boom(str):
        __slots__ = ()

        def encode(self, *args: Any, **kwargs: Any) -> bytes:
            raise AssertionError("encode called before the length check")

        def __contains__(self, item: object) -> bool:
            raise AssertionError("NUL scan before the length check")

    with pytest.raises(ValueError, match="longer than"):
        mcp_server.SearchInput(query=Boom("q" * (mcp_server.MAX_QUERY_CHARS + 1)))
    with pytest.raises(ValueError, match="longer than"):
        mcp_server.SearchInput(query="\x00" * (mcp_server.MAX_QUERY_CHARS + 1))


@pytest.mark.parametrize(
    ("model", "field", "limit", "extra"),
    [
        (mcp_server.SearchInput, "as_of", 64, {"query": "q"}),
        (mcp_server.ObservationInput, "observed_at", 64, {"text": "t"}),
        (mcp_server.ObservationInput, "text", mcp_server.MAX_TEXT_CEILING_CHARS, {}),
    ],
)
def test_date_and_text_caps_reject_oversized_input(
    model: type[mcp_server._Input], field: str, limit: int, extra: dict[str, str]
) -> None:
    with pytest.raises(ValueError, match="longer than"):
        model(**{**extra, field: "2" * (limit + 1)})


def test_mcp_server_shares_limits_with_the_engine() -> None:
    from agentmem import engine

    assert mcp_server.MAX_SOURCE_CHARS is engine.MAX_SOURCE_CHARS
    assert mcp_server.MAX_SEARCH_K is engine.MAX_SEARCH_K
    assert not hasattr(mcp_server, "MAX_K")
