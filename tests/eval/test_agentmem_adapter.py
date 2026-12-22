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
from agentmem.ingest.pipeline import ExtractionFailed
from agentmem.llm.base import LLMError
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


def reply(text, claim_ids=()):
    return {"answer": text, "claim_ids": list(claim_ids)}


def shown(llm):
    """The ``[claim_id, statement]`` pairs and the passages of the last synthesis prompt."""
    prompt = llm.prompts[-1]
    claims_part = prompt.split("Claims (id, statement):\n")[1]
    claims_text, passages_text = claims_part.split("\n\nPassages:\n")
    passages_text = passages_text.split("\n\nReply with")[0].split("\n\nSource passages")[0]
    claims = [json.loads(line) for line in claims_text.splitlines() if line != "(none)"]
    passages = [json.loads(line) for line in passages_text.splitlines() if line != "(none)"]
    return claims, passages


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
    llm.queue(reply("Alice lives in Paris."))
    assert "Paris" in system.answer("Where does Alice live?")
    assert '"Where does Alice live?"' in llm.prompts[-1]
    claims, _ = shown(llm)
    assert len(claims) == 1
    assert "Paris" in claims[0][1]


def test_drift_style_inputs_give_the_model_path_and_project(system, llm):
    empty = {"claims": []}
    llm.queue(empty, empty, empty, empty)
    system.reset()
    system.ingest(
        [
            BenchInput(text="# Lanternfish\n\nA server.\n", at=OLD, source="repo/README.md"),
            BenchInput(text="DEFAULT_PORT = 8710\n", at=OLD, source="repo/serve.py"),
            BenchInput(text="DEFAULT_PORT = 9200\n", at=NEW, source="repo/serve.py"),
            BenchInput(text="Alice lives in Paris.", at=OLD, source="session_1"),
        ]
    )
    prompts = llm.prompts[:4]
    assert all('Source path: "repo/serve.py"' in p for p in prompts[1:3])
    assert all('Project: "Lanternfish"' in p for p in prompts[:3])
    assert "Source path:" not in prompts[3]
    assert "Project:" not in prompts[3]


def test_citations_are_passed_through_and_invented_ids_dropped(system, llm):
    llm.queue(paris())
    system.reset()
    system.ingest(INPUTS[:1])
    llm.queue(reply("Paris"))
    system.answer("Where does Alice live?")
    claim_id = shown(llm)[0][0][0]
    llm.queue(reply("Alice lives in Paris.", [claim_id, "invented"]))
    result = system.answer_with_citations("Where does Alice live?")
    assert result is not None
    assert result.answer == "Alice lives in Paris."
    assert result.cited_claim_ids == [claim_id]


def test_a_synthesis_failure_gives_no_answer(system, llm):
    llm.queue(paris())
    system.reset()
    system.ingest(INPUTS[:1])
    llm.queue("not json")
    assert system.answer("Where does Alice live?") == NO_ANSWER


def test_explain_diagnoses_the_last_answer(system, llm):
    llm.queue(paris())
    system.reset()
    system.ingest(INPUTS[:1])
    llm.queue(reply("Paris"))
    system.answer("Where does Alice live?")
    info = system.explain("Paris")
    assert info["diagnosis"]["stage"] == "found"
    # The claim matches the question weakly (hashing embedder), so passages were added.
    assert info["source_fallback"] is True
    assert isinstance(info["best_claim_score"], float)
    assert info["cited_paths"] == []


def test_explain_without_diagnosis_still_reports_source_fallback(llm, router, hashing_embedder):
    created = AgentMemSystem(Settings(eval={"diagnose": False}), hashing_embedder, router)
    llm.queue(paris())
    created.ingest(INPUTS[:1])
    llm.queue(reply("Paris"))
    created.answer("Where does Alice live?")
    info = created.explain("Paris")
    assert "diagnosis" not in info
    assert info["source_fallback"] is True
    created.close()


def test_eval_diagnose_defaults_to_true():
    assert Settings().eval.diagnose is True


def test_harness_with_eval_diagnose_false_omits_diagnosis_and_keeps_source_fallback(
    tmp_path, llm, router, hashing_embedder
):
    settings = Settings(eval={"diagnose": False})
    created = AgentMemSystem(settings, hashing_embedder, router)
    try:
        items = [
            BenchItem(
                item_id="i1",
                inputs=INPUTS[:1],
                question="Where does Alice live?",
                gold_answer="Paris",
                query_type=QueryType.FACTUAL,
            )
        ]
        llm.queue(paris(), "A summary.", reply("Paris"))
        harness.run_benchmark("fake", items, created, FakeJudge(), settings, tmp_path / "out")
    finally:
        created.close()

    (line,) = [
        json.loads(text)
        for text in (tmp_path / "out" / "results" / "fake.jsonl").read_text().splitlines()
    ]
    assert line["error"] is None
    assert "diagnosis" not in line
    assert line["source_fallback"] is True
    assert isinstance(line["best_claim_score"], float)
    assert line["cited_paths"] == []
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert "diagnosis_stages" not in summary
    assert summary["source_fallback_answers"] == 1


def test_explain_tracks_last_as_of_and_clears_on_reset(system, llm):
    llm.queue(paris(), berlin())
    system.reset()
    system.ingest(INPUTS)
    llm.queue(reply("Paris"))
    system.answer("Where does Alice live?", BETWEEN)

    assert system.explain("Paris")["diagnosis"]["stage"] == "found"
    assert system.explain("Berlin")["diagnosis"]["stage"] == "contradiction"

    system.reset()
    info = system.explain("Paris")
    assert info["diagnosis"]["stage"] == "not_in_source"
    assert info["source_fallback"] is False
    assert info["best_claim_score"] is None
    assert info["cited_paths"] == []


def test_harness_with_agentmem_default_diagnose_writes_summary(
    tmp_path, llm, router, hashing_embedder
):
    settings = Settings()
    created = AgentMemSystem(settings, hashing_embedder, router)
    try:
        items = [
            BenchItem(
                item_id="i1",
                inputs=INPUTS[:1],
                question="Where does Alice live?",
                gold_answer="Paris",
                query_type=QueryType.FACTUAL,
            )
        ]
        llm.queue(paris(), "A summary.", reply("Paris"))
        harness.run_benchmark("fake", items, created, FakeJudge(), settings, tmp_path / "out")
    finally:
        created.close()

    (line,) = [
        json.loads(text)
        for text in (tmp_path / "out" / "results" / "fake.jsonl").read_text().splitlines()
    ]
    assert line["diagnosis"]["stage"] == "found"
    assert line["source_fallback"] is True
    assert isinstance(line["best_claim_score"], float)
    assert line["cited_paths"] == []
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["diagnosis_stages"] == {"found": 1}
    assert summary["source_fallback_answers"] == 1


def test_adapter_holds_no_prompt_of_its_own():
    from agentmem.eval.baselines import agentmem_adapter

    assert not hasattr(agentmem_adapter, "_PROMPT")


def test_as_of_returns_the_older_fact_after_a_contradiction(system, llm):
    llm.queue(paris(), berlin())
    system.reset()
    system.ingest(INPUTS)

    llm.queue(reply("Berlin"))
    system.answer("Where does Alice live?")
    current, _ = shown(llm)
    assert [text for _, text in current if "Berlin" in text and " to " not in text]

    llm.queue(reply("Paris"))
    system.answer("Where does Alice live?", BETWEEN)
    past, passages = shown(llm)
    assert len(past) == 1
    assert "Paris" in past[0][1]
    assert passages == []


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
    llm.queue(reply("Alice lives in Berlin."))
    assert "Berlin" in system.answer("Where does Alice live?")
    claims, _ = shown(llm)
    assert len(claims) == 1
    assert "Berlin" in claims[0][1]


def test_as_of_answer_text_holds_the_older_fact(system, llm):
    """AC 3: the returned text, not only the prompt data, holds the older fact."""
    llm.queue(paris(), berlin())
    system.reset()
    system.ingest(INPUTS)
    llm.queue(reply("Alice lived in Paris."))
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

    def __init__(self):
        self.closed = 0

    def close(self):
        self.closed += 1

    def judge(self, question, gold_answer, prediction):
        return Verdict.CORRECT


class FailsAfterClose(ScriptedLLM):
    """A model that raises on any call after ``close()`` and counts its closes."""

    def __init__(self):
        super().__init__(model_id="scripted-x")
        self.closed = 0

    def close(self):
        self.closed += 1

    def _next(self, call):
        if self.closed:
            raise RuntimeError("client is closed")
        return super()._next(call)


def test_three_items_with_resets_reach_the_model_and_close_the_router_once(hashing_embedder):
    llm = FailsAfterClose()
    router = ModelRouter(small={task: llm for task in TaskClass})
    created = AgentMemSystem(Settings(), hashing_embedder, router)
    for _ in range(3):
        created.reset()
        llm.queue(paris())
        before = len(llm.calls)
        created.ingest(INPUTS[:1])
        assert len(llm.calls) > before
        llm.queue(reply("Paris"))
        assert created.answer("Where does Alice live?") == "Paris"
        assert llm.closed == 0
    created.close()
    created.close()
    assert llm.closed == 1


def _eval_fake(monkeypatch, tmp_path, hashing_embedder, router, judge, items):
    monkeypatch.setitem(harness.BENCHMARKS, "fake", lambda path, limit: iter(items))
    monkeypatch.setattr(harness, "create_embedder", lambda settings: hashing_embedder)
    monkeypatch.setattr(harness.ModelRouter, "from_settings", lambda settings: router)
    monkeypatch.setattr(harness, "create_judge", lambda settings: judge)
    config = tmp_path / "cfg.toml"
    config.write_text('[embedding]\nprovider = "hashing"\ndim = 64\n')
    args = ["eval", "fake", "--system", "agentmem", "--config", str(config)]
    return main([*args, "--out", str(tmp_path / "out")])


def test_eval_closes_system_and_judge_once_also_when_the_run_raises(
    monkeypatch, tmp_path, hashing_embedder
):
    llm = FailsAfterClose()
    router = ModelRouter(small={task: llm for task in TaskClass})
    judge = FakeJudge()

    def boom(*args, **kwargs):
        raise RuntimeError("run failed")

    monkeypatch.setattr(harness, "run_benchmark", boom)
    assert _eval_fake(monkeypatch, tmp_path, hashing_embedder, router, judge, []) == 1
    assert llm.closed == 1
    assert judge.closed == 1


def test_failed_pieces_are_counted_and_the_rest_ingested(hashing_embedder):
    llm = ScriptedLLM(model_id="scripted-x")
    router = ModelRouter(small={task: llm for task in TaskClass})
    created = AgentMemSystem(Settings(max_observation_chars=30), hashing_embedder, router)
    llm.queue(LLMError("model down"), berlin(), "A summary.", "A summary.", "A summary.")
    created.ingest([BenchInput(text="Alice lives in Paris.\nAlice lives in Berlin.", at=OLD)])
    assert created.ingest_stats() == {"extraction_chunks": 2, "extraction_failed": 1}
    assert created._engine.stats().claims > 0
    created.close()


def test_an_item_whose_pieces_all_fail_raises_with_the_first_message(hashing_embedder):
    llm = ScriptedLLM(model_id="scripted-x")
    router = ModelRouter(small={task: llm for task in TaskClass})
    created = AgentMemSystem(Settings(), hashing_embedder, router)
    llm.queue(LLMError("model down"), LLMError("second"))
    with pytest.raises(ExtractionFailed, match="model down"):
        created.ingest(INPUTS)
    assert created.ingest_stats() == {"extraction_chunks": 2, "extraction_failed": 2}
    created.close()


def test_a_run_with_failing_extraction_reports_failures_and_item_errors(
    monkeypatch, tmp_path, hashing_embedder, router, llm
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
    llm.queue(LLMError("model down"), LLMError("model down"))
    assert _eval_fake(monkeypatch, tmp_path, hashing_embedder, router, FakeJudge(), items) == 0
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["extraction_failed"] == 2
    assert summary["extraction_chunks"] == 2
    assert summary["errors"] == 2
    lines = (tmp_path / "out" / "results" / "fake.jsonl").read_text().splitlines()
    assert all("ExtractionFailed" in json.loads(line)["error"] for line in lines)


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
    llm.queue(paris(), "A summary.", reply("Paris"), paris(), "A summary.", reply("Paris"))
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
