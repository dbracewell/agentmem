import json
from datetime import UTC, datetime

import pytest

from agentmem.config import Settings
from agentmem.eval import harness
from agentmem.eval.types import BenchInput, BenchItem, Verdict
from agentmem.models import QueryType


def item(n: int, *, update: bool = False) -> BenchItem:
    return BenchItem(
        item_id=f"q{n}",
        inputs=(BenchInput(text=f"fact {n}", at=datetime(2025, 1, 1, tzinfo=UTC)),),
        question=f"what is fact {n}?",
        gold_answer=f"fact {n}",
        query_type=QueryType.FACTUAL,
        tests_update=update,
    )


class FakeSystem:
    def __init__(self, fail_on: str | None = None) -> None:
        self.fail_on = fail_on
        self.resets = 0
        self.memory: list[str] = []

    def reset(self) -> None:
        self.resets += 1
        self.memory = []

    def ingest(self, items) -> None:
        self.memory.extend(i.text for i in items)

    def answer(self, question, as_of=None) -> str:
        if self.fail_on and self.fail_on in question:
            raise RuntimeError("boom")
        return self.memory[0]


class FakeJudge:
    model_id = "fake-judge"

    def judge(self, question, gold_answer, prediction) -> Verdict:
        return Verdict.CORRECT if gold_answer == prediction else Verdict.INCORRECT


def run(tmp_path, items, system=None, **kwargs):
    return harness.run_benchmark(
        "fake", items, system or FakeSystem(), FakeJudge(), Settings(), tmp_path / "out", **kwargs
    )


def test_writes_results_summary_and_manifest(tmp_path):
    result = run(tmp_path, [item(1), item(2, update=True)])

    out = tmp_path / "out"
    lines = (out / "results" / "fake.jsonl").read_text().splitlines()
    assert [json.loads(line)["item_id"] for line in lines] == ["q1", "q2"]
    assert json.loads(lines[0])["verdict"] == "correct"
    summary = json.loads((out / "summary.json").read_text())
    assert summary == result.summary
    assert summary["items"] == 2
    assert summary["judge_accuracy"] == 1.0
    assert summary["contradiction_judged"] == 1
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["config_hash"] == Settings().config_hash()
    assert manifest["model_ids"]["task:judge"] == "fake-judge"
    assert {"flags", "seed", "git_sha", "benchmark"} <= manifest.keys()
    assert set(manifest["model_endpoints"]) == {"extraction", "gardener", "synthesis", "judge"}


class Explaining(FakeSystem):
    def __init__(self, fail: bool = False) -> None:
        super().__init__()
        self.fail = fail

    def explain(self, gold_answer):
        if self.fail:
            raise RuntimeError("scan failed")
        return {"diagnosis": {"stage": "found"}, "source_fallback": True}


def read_lines(tmp_path):
    return [
        json.loads(line)
        for line in (tmp_path / "out" / "results" / "fake.jsonl").read_text().splitlines()
    ]


def test_explain_keys_are_merged_and_summarized(tmp_path):
    result = run(tmp_path, [item(1), item(2)], Explaining())

    lines = read_lines(tmp_path)
    assert all(line["diagnosis"] == {"stage": "found"} for line in lines)
    assert result.summary["diagnosis_stages"] == {"found": 2}
    assert result.summary["source_fallback_answers"] == 2


def test_explain_failure_leaves_the_item_answered_with_null_diagnosis(tmp_path):
    result = run(tmp_path, [item(1)], Explaining(fail=True))

    (line,) = read_lines(tmp_path)
    assert line["error"] is None
    assert line["verdict"] == "correct"
    assert line["diagnosis"] is None
    assert result.summary["diagnosis_stages"] == {}
    assert "source_fallback_answers" not in result.summary


def test_a_system_without_explain_is_unchanged(tmp_path):
    result = run(tmp_path, [item(1)])

    (line,) = read_lines(tmp_path)
    assert "diagnosis" not in line
    assert "source_fallback" not in line
    assert "diagnosis_stages" not in result.summary
    assert "source_fallback_answers" not in result.summary


def test_explain_failure_logs_warning_and_mixed_stages_are_summarized(tmp_path, caplog):
    class Mixed(FakeSystem):
        def __init__(self) -> None:
            super().__init__()
            self._calls = 0

        def explain(self, gold_answer):
            self._calls += 1
            if self._calls == 1:
                return {"diagnosis": {"stage": "found"}, "source_fallback": True}
            if self._calls == 2:
                raise RuntimeError("boom during explain")
            return {"diagnosis": {"stage": "retrieval"}, "source_fallback": False}

    with caplog.at_level("WARNING", logger="agentmem.eval.harness"):
        result = run(tmp_path, [item(1), item(2), item(3)], Mixed())

    lines = read_lines(tmp_path)
    assert [line["error"] for line in lines] == [None, None, None]
    assert [line["diagnosis"] for line in lines] == [
        {"stage": "found"},
        None,
        {"stage": "retrieval"},
    ]
    assert "q2" in caplog.text
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary == result.summary
    assert summary["diagnosis_stages"] == {"found": 1, "retrieval": 1}
    assert summary["source_fallback_answers"] == 1


def test_explain_without_diagnosis_omits_diagnosis_and_keeps_source_fallback(tmp_path):
    class FallbackOnly(FakeSystem):
        def explain(self, gold_answer):
            return {"source_fallback": False, "best_claim_score": None, "cited_paths": []}

    run(tmp_path, [item(1)], FallbackOnly())

    (line,) = read_lines(tmp_path)
    assert "diagnosis" not in line
    assert line["source_fallback"] is False
    assert line["best_claim_score"] is None
    assert line["cited_paths"] == []
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert "diagnosis_stages" not in summary
    assert summary["source_fallback_answers"] == 0


def test_non_callable_explain_attribute_is_ignored(tmp_path):
    system = FakeSystem()
    system.explain = None  # type: ignore[attr-defined]
    result = run(tmp_path, [item(1)], system)

    (line,) = read_lines(tmp_path)
    assert "diagnosis" not in line
    assert "source_fallback" not in line
    assert "diagnosis_stages" not in result.summary
    assert "source_fallback_answers" not in result.summary


def test_explain_cannot_overwrite_existing_line_keys(tmp_path):
    class Colliding(FakeSystem):
        def explain(self, gold_answer):
            return {"prediction": "overwritten", "error": "fake", "diagnosis": {"stage": "found"}}

    run(tmp_path, [item(1)], Colliding())

    (line,) = read_lines(tmp_path)
    assert line["prediction"] == "fact 1"
    assert line["error"] is None
    assert line["diagnosis"] == {"stage": "found"}


def test_manifest_endpoints_contain_no_secret(tmp_path):
    settings = Settings.model_validate(
        {
            "models": {
                "extraction": {
                    "base_url": "http://localhost:9000/v1?k=querysecret",
                    "api_key": "sk-TOPSECRET",
                    "extra_body": {"flag": "bodysecret"},
                }
            }
        }
    )
    out = tmp_path / "out"
    harness.run_benchmark("fake", [item(1)], FakeSystem(), FakeJudge(), settings, out)
    text = (out / "manifest.json").read_text()
    assert json.loads(text)["model_endpoints"]["extraction"]["host"] == "localhost:9000"
    for secret in ("TOPSECRET", "bodysecret", "querysecret"):
        assert secret not in text


def test_each_item_starts_from_a_reset_system(tmp_path):
    system = FakeSystem()
    run(tmp_path, [item(1), item(2)], system)
    assert system.resets == 2


def test_limit_caps_the_items(tmp_path):
    result = run(tmp_path, [item(1), item(2), item(3)], limit=2)
    assert result.summary["items"] == 2
    lines = (tmp_path / "out" / "results" / "fake.jsonl").read_text().splitlines()
    assert len(lines) == 2


def test_a_failing_item_is_recorded_and_the_run_continues(tmp_path):
    result = run(tmp_path, [item(1), item(2), item(3)], FakeSystem(fail_on="fact 2"))

    lines = [
        json.loads(line)
        for line in (tmp_path / "out" / "results" / "fake.jsonl").read_text().splitlines()
    ]
    assert [line["error"] is None for line in lines] == [True, False, True]
    assert lines[1]["error"] == "RuntimeError: boom"
    assert result.summary["errors"] == 1
    assert result.summary["answered"] == 2


def test_negative_limit_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        run(tmp_path, [item(1)], limit=-1)


def test_unknown_benchmark_is_an_error():
    with pytest.raises(harness.EvalError):
        harness.load_items("nope")


def test_agentmem_system_needs_models_configured():
    # The default tiering mode needs no frontier model, and building clients needs no network.
    settings = Settings(eval={"system": "agentmem"}, embedding={"provider": "hashing", "dim": 64})
    system = harness.create_system(settings)
    assert type(system).__name__ == "AgentMemSystem"
