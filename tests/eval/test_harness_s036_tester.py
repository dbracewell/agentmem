"""Extra checks for the eval harness (S-036): limits, judge failures and the run files."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from agentmem.config import Settings
from agentmem.eval import harness
from agentmem.eval.types import BenchInput, BenchItem, Verdict
from agentmem.llm.base import LLMError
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


class RecordingSystem:
    def __init__(self, fail_on: str | None = None) -> None:
        self.fail_on = fail_on
        self.memory: list[str] = []

    def reset(self) -> None:
        self.memory = []

    def ingest(self, items) -> None:
        self.memory.extend(i.text for i in items)

    def answer(self, question, as_of=None) -> str:
        if self.fail_on and self.fail_on in question:
            raise LLMError("the model endpoint is down")
        return self.memory[0]


class ConstJudge:
    def __init__(self, verdict: Verdict = Verdict.CORRECT, fail_on: str | None = None) -> None:
        self.model_id = "const-judge"
        self.verdict = verdict
        self.fail_on = fail_on

    def judge(self, question, gold_answer, prediction) -> Verdict:
        if self.fail_on and self.fail_on in question:
            raise LLMError("judge unreachable")
        return self.verdict


def run(tmp_path, items, system=None, judge=None, **kwargs):
    return harness.run_benchmark(
        "fake",
        items,
        system or RecordingSystem(),
        judge or ConstJudge(),
        Settings(),
        tmp_path / "out",
        **kwargs,
    )


def lines(tmp_path):
    path = tmp_path / "out" / "results" / "fake.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize("limit", [0, None, 5])
def test_limit_never_runs_more_than_the_items(tmp_path, limit):
    items = [item(1), item(2)]
    result = run(tmp_path, items, limit=limit)
    expected = len(items) if limit is None else min(limit, len(items))
    assert result.summary["items"] == expected
    assert len(lines(tmp_path)) == expected


def test_limit_zero_writes_an_empty_results_file(tmp_path):
    system = RecordingSystem()
    result = run(tmp_path, [item(1)], system, limit=0)
    assert (tmp_path / "out" / "results" / "fake.jsonl").read_text() == ""
    assert system.memory == []
    assert result.summary["answered"] == 0
    assert result.summary["errors"] == 0
    assert result.summary["judge_accuracy"] is None
    assert result.summary["token_f1"] is None
    assert result.summary["exact_match"] is None
    assert result.summary["latency_p95_seconds"] is None


def test_a_judge_failure_is_recorded_like_any_other_item_failure(tmp_path):
    result = run(tmp_path, [item(1), item(2), item(3)], judge=ConstJudge(fail_on="fact 2"))

    rows = lines(tmp_path)
    assert [row["error"] is None for row in rows] == [True, False, True]
    assert rows[1]["error"].startswith("LLMError:")
    assert [rows[1][key] for key in ("prediction", "verdict", "token_f1", "exact_match")] == (
        [None] * 4
    )
    assert result.summary["errors"] == 1
    assert result.summary["answered"] == 2


def test_unparseable_verdicts_stay_out_of_the_accuracy(tmp_path):
    result = run(tmp_path, [item(1), item(2)], judge=ConstJudge(Verdict.UNPARSEABLE))

    assert [row["verdict"] for row in lines(tmp_path)] == ["unparseable", "unparseable"]
    assert result.summary["judge_unparseable"] == 2
    assert result.summary["judge_judged"] == 0
    assert result.summary["judge_accuracy"] is None


def test_a_second_run_replaces_the_previous_results(tmp_path):
    run(tmp_path, [item(1), item(2), item(3)])
    run(tmp_path, [item(4)])

    assert [row["item_id"] for row in lines(tmp_path)] == ["q4"]
    assert json.loads((tmp_path / "out" / "summary.json").read_text())["items"] == 1


def test_manifest_records_the_benchmark_limit_and_system(tmp_path):
    run(tmp_path, [item(1), item(2)], limit=1, system_name="agentmem")

    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text())
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert manifest["benchmark"] == "fake"
    assert manifest["limit"] == 1
    assert manifest["system"] == "agentmem" == summary["system"]
    assert manifest["started_at"]
    assert manifest["seconds"] >= 0


def test_load_items_passes_the_limit_and_path_to_every_loader(tmp_path):
    corpus = tmp_path / "drift"
    corpus.mkdir()
    (corpus / "sources.jsonl").write_text(
        '{"id": "v1", "source": "a.md", "at": "2025-01-01T00:00:00+00:00", "text": "one"}\n'
        '{"id": "v2", "source": "a.md", "at": "2025-02-01T00:00:00+00:00", "text": "two"}\n'
    )
    (corpus / "questions.jsonl").write_text(
        '{"id": "q1", "at": "2025-01-01T00:00:00+00:00", "question": "what?",'
        ' "answer": "one", "query_type": "factual", "tests_update": false}\n'
        '{"id": "q2", "at": "2025-02-01T00:00:00+00:00", "question": "what now?",'
        ' "answer": "two", "query_type": "factual", "tests_update": true}\n'
    )

    first = list(harness.load_items("drift", corpus, 1))
    everything = list(harness.load_items("drift", corpus))
    assert [i.item_id for i in first] == ["q1"]
    assert [i.item_id for i in everything] == ["q1", "q2"]
    assert [inp.text for inp in everything[1].inputs] == ["one", "two"]


def test_the_shipped_drift_corpus_runs_through_the_harness(tmp_path, monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[2])

    items = list(harness.load_items("drift"))
    assert items
    result = harness.run_benchmark(
        "drift", items, RecordingSystem(), ConstJudge(), Settings(), tmp_path / "out", limit=2
    )

    rows = (tmp_path / "out" / "results" / "drift.jsonl").read_text().splitlines()
    assert result.summary["items"] == 2 == len(rows)
    assert json.loads(rows[0])["item_id"] == items[0].item_id


def test_a_dataset_that_cannot_be_read_fails_before_anything_is_written(tmp_path):
    def boom():
        yield item(1)
        raise OSError("the disk went away")

    out = tmp_path / "out"
    with pytest.raises(OSError):
        harness.run_benchmark("fake", boom(), RecordingSystem(), ConstJudge(), Settings(), out)
    assert not (out / "summary.json").exists()
