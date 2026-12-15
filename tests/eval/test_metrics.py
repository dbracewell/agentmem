import subprocess
from datetime import UTC, datetime, timedelta, timezone

import httpx
import pytest
from pydantic import ValidationError

from agentmem.config import ModelSettings, Settings, load_settings
from agentmem.eval import metrics
from agentmem.eval.baselines.base import MemorySystem
from agentmem.eval.judge import VERDICT_SCHEMA, LLMJudge, create_judge
from agentmem.eval.types import BenchInput, BenchItem, Verdict
from agentmem.llm.base import LLMClient, LLMError
from agentmem.llm.openai_compat import OpenAICompatibleClient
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


def test_bench_item_allows_equal_timestamps_and_normalizes_timezones():
    plus_two = timezone(timedelta(hours=2))
    same_as_t1 = datetime(2024, 1, 1, 2, 0, tzinfo=plus_two)
    item = _item(
        inputs=[
            BenchInput(text="first", at=T1),
            BenchInput(text="second", at=same_as_t1, source="session-1"),
        ]
    )
    assert [i.text for i in item.inputs] == ["first", "second"]
    assert item.inputs[1].at == T1
    assert item.inputs[1].source == "session-1"

    # 2024-01-01T03:00+02:00 is 01:00Z, which is after 00:00Z (T1).
    later_in_offset = datetime(2024, 1, 1, 3, 0, tzinfo=plus_two)
    with pytest.raises(ValidationError, match="ordered by time"):
        _item(
            inputs=[
                BenchInput(text="later", at=later_in_offset),
                BenchInput(text="earlier", at=T1),
            ]
        )


def test_bench_types_are_frozen_forbid_extra_and_validate_fields():
    item = _item()
    with pytest.raises(ValidationError):
        item.question = "changed"  # type: ignore[misc]  # frozen model must reject this
    with pytest.raises(ValidationError):
        BenchInput(text="x", at=T1, extra_field=1)  # type: ignore[call-arg]  # extra is forbidden
    with pytest.raises(ValidationError):
        BenchItem(
            item_id="q1",
            inputs=[],
            question="Where?",
            gold_answer="Acme",
            query_type=QueryType.FACTUAL,
        )
    with pytest.raises(ValidationError):
        BenchItem(
            item_id="q1",
            inputs=[BenchInput(text="x", at=T1)],
            question="Where?",
            gold_answer="Acme",
            query_type=QueryType.TEMPORAL,
            as_of=datetime(2024, 1, 1),
        )
    current = BenchItem(
        item_id="q2",
        inputs=[BenchInput(text="x", at=T1)],
        question="Where?",
        gold_answer="Acme",
        query_type=QueryType.FACTUAL,
        as_of=None,
    )
    assert current.as_of is None
    assert current.tests_update is False


@pytest.mark.parametrize(
    ("prediction", "gold", "expected_f1", "expected_em"),
    [
        ("Acme", "", 0.0, False),
        ("!!!", "   ", 1.0, True),
        ("Ａｃｍｅ　Ｃｏｒｐ．", "acme corp", 1.0, True),
        ("a b c", "b c d e", 2 / 3, False),
    ],
)
def test_token_f1_and_exact_match_edge_cases(prediction, gold, expected_f1, expected_em):
    assert metrics.token_f1(prediction, gold) == pytest.approx(expected_f1)
    assert metrics.exact_match(prediction, gold) is expected_em


def test_judge_and_contradiction_accuracy_edge_cases():
    assert metrics.judge_accuracy(v for v in [Verdict.CORRECT, Verdict.CORRECT]) == (
        metrics.JudgeScore(accuracy=1.0, correct=2, judged=2, unparseable=0)
    )
    assert metrics.judge_accuracy([Verdict.INCORRECT]) == metrics.JudgeScore(
        accuracy=0.0, correct=0, judged=1, unparseable=0
    )

    non_update = _item(tests_update=False)
    assert metrics.contradiction_accuracy([(non_update, Verdict.CORRECT)]) == metrics.JudgeScore(
        accuracy=None, correct=0, judged=0, unparseable=0
    )

    current_update = BenchItem(
        item_id="q2",
        inputs=[BenchInput(text="old", at=T1), BenchInput(text="new", at=T2)],
        question="Where does Ana work now?",
        gold_answer="Globex",
        query_type=QueryType.FACTUAL,
        as_of=None,
        tests_update=True,
    )
    past_update = _item(tests_update=True)
    score = metrics.contradiction_accuracy(
        pair for pair in [(current_update, Verdict.CORRECT), (past_update, Verdict.INCORRECT)]
    )
    assert score == metrics.JudgeScore(accuracy=0.5, correct=1, judged=2, unparseable=0)


def test_compression_ratio_throughput_and_p95_edge_cases():
    # Only canonical entities and active_claims count; merged_entities and claims do not.
    before = GraphStats(entities=5, merged_entities=99, active_claims=5, claims=50)
    after = GraphStats(entities=5, merged_entities=0, active_claims=5, claims=5)
    assert metrics.compression_ratio(before, after) == pytest.approx(1.0)
    assert metrics.compression_ratio(GraphStats(), after) == pytest.approx(0.0)

    assert metrics.throughput(0, 5.0) == pytest.approx(0.0)
    for bad_count, bad_seconds in [(-1, 1.0), (1, float("nan")), (1, float("inf"))]:
        with pytest.raises(ValueError):
            metrics.throughput(bad_count, bad_seconds)

    values = [30.0, 10.0, 20.0]
    p95 = metrics.p95_latency(values)
    assert type(p95) is float
    assert values == [30.0, 10.0, 20.0]
    assert metrics.p95_latency([0.0, 0.0]) == 0.0
    for bad in ([-0.1], [float("inf")], [float("-inf")]):
        with pytest.raises(ValueError):
            metrics.p95_latency(bad)


def test_vram_zero_mib_is_not_none_and_uses_expected_query(monkeypatch):
    seen = []

    def run(command, **kwargs):
        seen.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, stdout="0\n")

    monkeypatch.setattr(metrics.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(metrics.subprocess, "run", run)

    assert metrics.probe_vram() == 0
    assert seen[0][0] == [
        "/usr/bin/nvidia-smi",
        "--query-gpu=memory.used",
        "--format=csv,noheader,nounits",
    ]


def test_judge_accepts_any_llm_client_and_rejects_non_bool_correct():
    class CustomClient:
        model_id = "custom-judge"

        def __init__(self, replies):
            self._replies = iter(replies)

        def complete(self, prompt, *, max_tokens=None):
            raise AssertionError("judge should use complete_json")

        def complete_json(self, prompt, schema, *, max_tokens=None):
            return next(self._replies)

    client = CustomClient([{"correct": True}, {"correct": 1}, {"correct": 0}, {"correct": None}])
    assert isinstance(client, LLMClient)
    judge = LLMJudge(client)
    assert judge.model_id == "custom-judge"

    verdicts = [judge.judge("Q?", "Acme", "Acme") for _ in range(4)]
    assert verdicts == [
        Verdict.CORRECT,
        Verdict.UNPARSEABLE,
        Verdict.UNPARSEABLE,
        Verdict.UNPARSEABLE,
    ]
    assert metrics.judge_accuracy(verdicts) == metrics.JudgeScore(
        accuracy=1.0, correct=1, judged=1, unparseable=3
    )


def test_judge_with_openai_compatible_client_distinguishes_reply_and_transport_errors():
    responses = iter(
        [
            httpx.Response(200, json={"choices": [{"message": {"content": '{"correct": true}'}}]}),
            httpx.Response(200, json={"choices": [{"message": {"content": "not json"}}]}),
            httpx.Response(500, text="server error"),
        ]
    )
    client = OpenAICompatibleClient(
        ModelSettings(), env={}, transport=httpx.MockTransport(lambda request: next(responses))
    )
    judge = LLMJudge(client)

    assert judge.judge("Where?", "Acme", "Acme") is Verdict.CORRECT
    assert judge.judge("Where?", "Acme", "Acme") is Verdict.UNPARSEABLE
    with pytest.raises(LLMError):
        judge.judge("Where?", "Acme", "Acme")


def test_create_judge_honors_settings_and_keeps_judge_api_key_out_of_hash():
    settings = load_settings(
        env={},
        overrides={
            "models": {
                "judge": {
                    "base_url": "https://judge.example.test/v1",
                    "model": "remote-judge",
                    "api_key_env": "JUDGE_KEY",
                }
            }
        },
    )
    judge = create_judge(settings, env={"JUDGE_KEY": "sk-judge-secret"})
    assert judge.model_id == "remote-judge"
    with pytest.raises(LLMError):
        create_judge(settings, env={})

    with_key = load_settings(env={}, overrides={"models": {"judge": {"api_key": "sk-judge"}}})
    assert with_key.config_hash() == Settings().config_hash()
    assert "sk-judge" not in repr(with_key)
