"""``engine.as_of`` honours ``known_at`` for superseded_by and provenance (S-022)."""

from datetime import UTC, datetime, timedelta

import pytest

from agentmem.config import Settings
from agentmem.engine import MemoryEngine
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.routing import ModelRouter, TaskClass

OLD = "Alice lives in Paris."
NEW = "Alice lives in Berlin."
VALID = datetime(2022, 1, 1, tzinfo=UTC)


def _claim(obj, quote, anchor):
    return {
        "subject": "Alice",
        "subject_type": "person",
        "predicate": "lives_in",
        "object": obj,
        "object_type": "place",
        "temporal_anchor": anchor,
        "confidence": 0.9,
        "quote": quote,
    }


@pytest.fixture
def llm():
    return ScriptedLLM(model_id="scripted-x")


@pytest.fixture
def engine(fixed_clock, hashing_embedder, llm):
    router = ModelRouter(small={task: llm for task in TaskClass})
    with MemoryEngine.open(
        Settings(db_path=":memory:"), clock=fixed_clock, embedder=hashing_embedder, router=router
    ) as opened:
        yield opened


def _ingest(engine, llm, tmp_path, name, text, claim):
    note = tmp_path / name
    note.write_text(f"# Note\n\n{text}\n")
    llm.queue({"claims": [claim]})
    assert engine.ingest_path(note).errors == []


@pytest.fixture
def history(engine, llm, tmp_path, fixed_clock):
    """Paris is ingested at T0; Berlin supersedes it ten days later. Returns (T0, T1)."""
    t0 = fixed_clock.now()
    _ingest(engine, llm, tmp_path, "old.md", OLD, _claim("Paris", OLD, "2020-01-01"))
    fixed_clock.advance(timedelta(days=10))
    t1 = fixed_clock.now()
    _ingest(engine, llm, tmp_path, "new.md", NEW, _claim("Berlin", NEW, "2023-06-01"))
    return t0, t1


def test_known_at_before_the_supersession_hides_the_successor(engine, history):
    t0, t1 = history
    known = t0 + timedelta(days=5)

    [view] = engine.as_of("Alice", VALID, "lives_in", known_at=known)

    assert view.object == "Paris"
    assert view.superseded_by is None


def test_without_known_at_the_successor_is_shown(engine, history):
    [view] = engine.as_of("Alice", VALID, "lives_in")

    assert view.object == "Paris"
    assert view.superseded_by is not None


def test_known_at_after_the_supersession_shows_the_successor(engine, history):
    _, t1 = history

    [view] = engine.as_of("Alice", VALID, "lives_in", known_at=t1 + timedelta(days=1))

    assert view.superseded_by is not None


def test_provenance_recorded_after_known_at_is_left_out(engine, history, fixed_clock):
    t0, _ = history
    store = engine._store
    [current] = engine.as_of("Alice", VALID, "lives_in")
    first = store.get_provenance(current.claim_id, live_only=True)[0]
    late = fixed_clock.now() + timedelta(days=30)
    store.add_provenance(
        first.model_copy(
            update={
                "quote": "Alice moved to Paris.",
                "added_at": late,
                "start_offset": 0,
                "end_offset": 5,
            }
        )
    )
    known = t0 + timedelta(days=5)

    [early] = engine.as_of("Alice", VALID, "lives_in", known_at=known)
    [now] = engine.as_of("Alice", VALID, "lives_in")

    assert [p.quote for p in early.provenance] == [OLD]
    assert [p.quote for p in now.provenance] == [OLD, "Alice moved to Paris."]
