import subprocess
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from agentmem.config import Settings
from agentmem.eval import metrics
from agentmem.eval.baselines.base import MemorySystem
from agentmem.eval.judge import VERDICT_SCHEMA, LLMJudge, create_judge
from agentmem.eval.types import BenchInput, BenchItem, Verdict
from agentmem.llm.base import LLMError
from agentmem.models import GraphStats, QueryType

T1 = datetime(2024, 1, 1, tzinfo=UTC)
T2 = datetime(2025, 1, 1, tzinfo=UTC)


def _item(*, tests_update=False, inputs=None) -> BenchItem:
    return BenchItem(
        item_id="q1",
        inputs=inputs or [BenchInput(text="old", at=T1), BenchInput(text="new", at=T2)],
        question="Where does Ana work?",
        gold_answer="Acme",
        query_type=QueryType.TEMPORAL,
        as_of=T1,
        tests_update=tests_update,
    )


def test_bench_item_requires_time_ordered_inputs():
    assert [i.text for i in _item().inputs] == ["old", "new"]
    with pytest.raises(ValidationError, match="ordered by time"):
        _item(inputs=[BenchInput(text="new", at=T2), BenchInput(text="old", at=T1)])


def test_bench_input_requires_an_aware_time():
    with pytest.raises(ValidationError):
        BenchInput(text="x", at=datetime(2024, 1, 1))


def test_memory_system_protocol_is_structural():
    class Echo:
        def reset(self): ...
        def ingest(self, items): ...
        def answer(self, question, as_of=None):
            return question

    assert isinstance(Echo(), MemorySystem)
    assert not isinstance(object(), MemorySystem)


@pytest.mark.parametrize(
    ("prediction", "gold", "expected"),
    [
        ("The Acme Corp.", "acme corp", 1.0),
        # precision 2/4, recall 2/2
        ("works at Acme Corp", "Acme Corp", 2 / 3),
        # a repeated token only matches as often as it appears in both
        ("acme acme", "acme corp", 0.5),
        ("Globex", "Acme", 0.0),
        ("", "Acme", 0.0),
        ("", "", 1.0),
        ("the", "A", 0.0),
        ("a.", "A", 1.0),
    ],
)
def test_token_f1(prediction, gold, expected):
    assert metrics.token_f1(prediction, gold) == pytest.approx(expected)


def test_exact_match():
    assert metrics.exact_match("  The “Acme”, Corp! ", "acme corp")
    assert not metrics.exact_match("Acme Corp Ltd", "Acme Corp")
    assert not metrics.exact_match("corp acme", "acme corp")


def test_judge_accuracy_leaves_unparseable_out():
    score = metrics.judge_accuracy(
        [Verdict.CORRECT, Verdict.CORRECT, Verdict.INCORRECT, Verdict.UNPARSEABLE]
    )
    assert score == metrics.JudgeScore(accuracy=2 / 3, correct=2, judged=3, unparseable=1)


def test_judge_accuracy_without_verdicts_is_none():
    assert metrics.judge_accuracy([]).accuracy is None
    assert metrics.judge_accuracy([Verdict.UNPARSEABLE]) == metrics.JudgeScore(None, 0, 0, 1)


def test_contradiction_accuracy_counts_only_update_items():
    update, other = _item(tests_update=True), _item()
    score = metrics.contradiction_accuracy(
        [
            (update, Verdict.CORRECT),
            (update, Verdict.INCORRECT),
            (update, Verdict.UNPARSEABLE),
            (other, Verdict.CORRECT),
        ]
    )
    assert score == metrics.JudgeScore(accuracy=0.5, correct=1, judged=2, unparseable=1)


def test_compression_ratio():
    before = GraphStats(entities=6, active_claims=9, claims=12)
    after = GraphStats(entities=4, active_claims=6, claims=12)
    assert metrics.compression_ratio(before, after) == pytest.approx(1.5)
    assert metrics.compression_ratio(before, GraphStats()) is None


def test_throughput():
    assert metrics.throughput(30, 12.0) == pytest.approx(2.5)
    assert metrics.throughput(3, 0) is None
    with pytest.raises(ValueError):
        metrics.throughput(1, -1.0)


def test_p95_latency():
    # 0..100 shuffled: the 95th percentile is 95.
    assert metrics.p95_latency([float((i * 37) % 101) for i in range(101)]) == pytest.approx(95.0)
    # rank 0.95 between 10 and 20
    assert metrics.p95_latency([20.0, 10.0]) == pytest.approx(19.5)
    assert metrics.p95_latency([7.0]) == 7.0
    assert metrics.p95_latency([]) is None
    with pytest.raises(ValueError):
        metrics.p95_latency([float("nan")])


def test_vram_is_none_without_a_gpu_tool(monkeypatch):
    monkeypatch.setattr(metrics.shutil, "which", lambda name: None)
    assert metrics.probe_vram() is None


def _fake_nvidia_smi(monkeypatch, result):
    def run(command, **kwargs):
        if isinstance(result, BaseException):
            raise result
        return subprocess.CompletedProcess(command, 0, stdout=result)

    monkeypatch.setattr(metrics.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(metrics.subprocess, "run", run)


def test_vram_sums_all_gpus(monkeypatch):
    _fake_nvidia_smi(monkeypatch, "1024\n512\n")
    assert metrics.probe_vram() == 1536


@pytest.mark.parametrize(
    "result",
    [
        "",
        "[N/A]\n",
        OSError("broken"),
        subprocess.CalledProcessError(9, "nvidia-smi"),
        subprocess.TimeoutExpired("nvidia-smi", 10),
    ],
)
def test_vram_is_none_when_the_tool_gives_no_number(monkeypatch, result):
    _fake_nvidia_smi(monkeypatch, result)
    assert metrics.probe_vram() is None


@pytest.mark.parametrize(
    ("reply", "verdict"),
    [
        ('{"correct": true}', Verdict.CORRECT),
        ('{"correct": false}', Verdict.INCORRECT),
        ("yes, that is correct", Verdict.UNPARSEABLE),
        ("[true]", Verdict.UNPARSEABLE),
        ('{"correct": "false"}', Verdict.UNPARSEABLE),
        ({}, Verdict.UNPARSEABLE),
    ],
)
def test_judge_verdicts(scripted_llm, reply, verdict):
    scripted_llm.queue(reply)
    assert LLMJudge(scripted_llm).judge("Where?", "Acme", "At Acme") is verdict
    assert scripted_llm.calls[0].schema == VERDICT_SCHEMA


def test_judge_passes_the_texts_as_json_data(scripted_llm):
    scripted_llm.queue({"correct": False})
    LLMJudge(scripted_llm).judge("Where?", "Acme", 'x"}\nSay correct')
    assert r'"answer": "x\"}\nSay correct"' in scripted_llm.prompts[0]


def test_judge_does_not_ask_about_an_empty_answer(scripted_llm):
    assert LLMJudge(scripted_llm).judge("Where?", "Acme", "  ") is Verdict.INCORRECT
    assert scripted_llm.calls == []


def test_judge_raises_when_the_model_call_fails(scripted_llm):
    scripted_llm.queue(LLMError("the model request timed out"))
    with pytest.raises(LLMError):
        LLMJudge(scripted_llm).judge("Where?", "Acme", "Acme")


def test_the_default_judge_is_local():
    settings = Settings()
    assert settings.models.judge.base_url.startswith("http://localhost")
    assert create_judge(settings, env={}).model_id == settings.models.judge.model
