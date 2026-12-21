"""The AgentMem MemorySystem adapter, offline: ScriptedLLM and HashingEmbedder."""

import json
from datetime import UTC, datetime

import pytest

from agentmem.cli import main
from agentmem.config import Settings
from agentmem.eval import harness
from agentmem.eval.baselines.agentmem_adapter import NO_ANSWER, AgentMemSystem, _pieces
from agentmem.eval.baselines.base import MemorySystem
from agentmem.eval.types import BenchInput, BenchItem, Verdict
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.routing import ModelRouter, TaskClass
from agentmem.models import QueryType

OLD = datetime(2024, 1, 1, tzinfo=UTC)
NEW = datetime(2024, 6, 1, tzinfo=UTC)
BETWEEN = datetime(2024, 3, 1, tzinfo=UTC)


def claim(obj, quote):
    return {
        "subject": "Alice",
        "subject_type": "person",
        "predicate": "lives_in",
        "object": obj,
        "object_type": "place",
        "temporal_anchor": None,
        "confidence": 0.9,
        "quote": quote,
    }


def paris():
    return {"claims": [claim("Paris", "Alice lives in Paris.")]}


def berlin():
    return {"claims": [claim("Berlin", "Alice lives in Berlin.")]}


INPUTS = (
    BenchInput(text="Alice lives in Paris.", at=OLD),
    BenchInput(text="Alice lives in Berlin.", at=NEW),
)


def prompt_data(llm):
    """The JSON data line of the last prompt."""
    return json.loads(llm.prompts[-1].splitlines()[-3])


@pytest.fixture
def llm():
    return ScriptedLLM(model_id="scripted-x")


@pytest.fixture
def router(llm):
    return ModelRouter(small={task: llm for task in TaskClass})


@pytest.fixture
def system(router, hashing_embedder):
    created = AgentMemSystem(Settings(), hashing_embedder, router)
    yield created
    created.close()


def test_is_a_memory_system(system):
    assert isinstance(system, MemorySystem)


def test_ingest_then_answer_contains_the_fact(system, llm):
    llm.queue(paris())
    system.reset()
    system.ingest(INPUTS[:1])
    llm.queue("Alice lives in Paris.")
    assert "Paris" in system.answer("Where does Alice live?")
    data = prompt_data(llm)
    assert data["question"] == "Where does Alice live?"
    assert [f["object"] for f in data["facts"]] == ["Paris"]


def test_as_of_returns_the_older_fact_after_a_contradiction(system, llm):
    llm.queue(paris(), berlin())
    system.reset()
    system.ingest(INPUTS)

    llm.queue("Berlin")
    system.answer("Where does Alice live?")
    current = prompt_data(llm)
    assert [f["object"] for f in current["facts"] if f["valid_to"] is None] == ["Berlin"]

    llm.queue("Paris")
    system.answer("Where does Alice live?", BETWEEN)
    past = prompt_data(llm)
    assert [f["object"] for f in past["facts"]] == ["Paris"]
    assert past["passages"] == []


def test_reset_empties_the_store(system, llm):
    llm.queue(paris())
    system.reset()
    system.ingest(INPUTS[:1])
    assert system._engine.stats().claims > 0
    system.reset()
    assert system._engine.stats().claims == 0
    before = len(llm.calls)
    assert system.answer("Where does Alice live?") == NO_ANSWER
    assert len(llm.calls) == before


def test_answer_without_reset_opens_an_empty_store(system):
    assert system.answer("anything") == NO_ANSWER


def test_two_runs_do_not_leak_into_each_other(system, llm):
    """AC 1: after a reset, an answer sees only the facts of the second run."""
    llm.queue(paris())
    system.reset()
    system.ingest(INPUTS[:1])
    system.reset()
    llm.queue(berlin())
    system.ingest(INPUTS[1:])
    llm.queue("Alice lives in Berlin.")
    assert "Berlin" in system.answer("Where does Alice live?")
    assert [f["object"] for f in prompt_data(llm)["facts"]] == ["Berlin"]


def test_as_of_answer_text_holds_the_older_fact(system, llm):
    """AC 3: the returned text, not only the prompt data, holds the older fact."""
    llm.queue(paris(), berlin())
    system.reset()
    system.ingest(INPUTS)
    llm.queue("Alice lived in Paris.")
    assert "Paris" in system.answer("Where did Alice live?", BETWEEN)


def test_ingest_honours_the_disable_gardener_ablation(llm, router, hashing_embedder):
    """Ingesting still extracts claims; the Gardener jobs do not run."""
    disabled = AgentMemSystem(
        Settings(ablation={"disable_gardener": True}), hashing_embedder, router
    )
    llm.queue(paris())
    disabled.ingest(INPUTS[:1])
    assert disabled._engine.stats().claims > 0
    assert disabled._engine.run_gardener_once().runs == []
    disabled.close()


def test_long_text_is_split_under_the_observation_limit(router, llm, hashing_embedder):
    created = AgentMemSystem(Settings(max_observation_chars=50), hashing_embedder, router)
    llm.queue(*[{"claims": []} for _ in range(10)])
    created.ingest([BenchInput(text="word " * 40, at=OLD)])
    assert len(llm.calls) > 1
    created.close()


def test_pieces_cut_at_whitespace():
    assert _pieces("aaa bbb ccc", 7) == ["aaa bbb", "ccc"]
    assert _pieces("abcdefghij", 4) == ["abcd", "efgh", "ij"]
    assert _pieces("  ", 4) == []


def test_top_k_must_be_positive(router, hashing_embedder):
    with pytest.raises(ValueError):
        AgentMemSystem(Settings(), hashing_embedder, router, top_k=0)


def test_create_system_selects_agentmem(monkeypatch, router, hashing_embedder):
    monkeypatch.setattr(harness, "create_embedder", lambda settings: hashing_embedder)
    monkeypatch.setattr(harness.ModelRouter, "from_settings", lambda settings: router)
    created = harness.create_system(Settings(eval={"system": "agentmem"}))
    assert isinstance(created, AgentMemSystem)


class FakeJudge:
    model_id = "fake-judge"

    def judge(self, question, gold_answer, prediction):
        return Verdict.CORRECT


def test_eval_fake_runs_offline_with_the_agentmem_system(
    monkeypatch, tmp_path, hashing_embedder, router, llm, capsys
):
    items = [
        BenchItem(
            item_id=f"i{n}",
            inputs=INPUTS[:1],
            question="Where does Alice live?",
            gold_answer="Paris",
            query_type=QueryType.FACTUAL,
        )
        for n in (1, 2)
    ]
    monkeypatch.setitem(harness.BENCHMARKS, "fake", lambda path, limit: iter(items))
    monkeypatch.setattr(harness, "create_embedder", lambda settings: hashing_embedder)
    monkeypatch.setattr(harness.ModelRouter, "from_settings", lambda settings: router)
    monkeypatch.setattr(harness, "create_judge", lambda settings: FakeJudge())
    # Per item: extraction, a community summary (Gardener), then synthesis.
    llm.queue(paris(), "A summary.", "Paris", paris(), "A summary.", "Paris")
    config = tmp_path / "cfg.toml"
    config.write_text('[embedding]\nprovider = "hashing"\ndim = 64\n')
    out = tmp_path / "out"

    args = ["eval", "fake", "--system", "agentmem", "--config", str(config), "--out", str(out)]
    code = main(args)

    assert code == 0, capsys.readouterr().err
    summary = json.loads((out / "summary.json").read_text())
    assert summary["system"] == "agentmem"
    assert (summary["items"], summary["errors"]) == (2, 0)
    lines = (out / "results" / "fake.jsonl").read_text().splitlines()
    assert [json.loads(line)["prediction"] for line in lines] == ["Paris", "Paris"]
