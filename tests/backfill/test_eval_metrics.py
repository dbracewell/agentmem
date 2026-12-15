from datetime import UTC, datetime

import pytest

from agentmem.eval import metrics
from agentmem.eval.types import BenchInput, BenchItem, Verdict
from agentmem.models import GraphStats, QueryType


def test_exact_match_and_token_f1_normalize_case_punctuation_and_articles():
    assert metrics.exact_match("The Paris!", "paris")
    assert not metrics.exact_match("Paris", "London")
    assert metrics.token_f1("the cat sat", "cat sat down") == pytest.approx(2 * 2 / 5)
    assert metrics.token_f1("", "") == 1.0
    assert metrics.token_f1("x", "") == 0.0


def test_single_letter_answer_is_not_dropped_as_an_article():
    assert metrics.exact_match("A", "a")
    assert not metrics.exact_match("A", "B")


def test_judge_accuracy_leaves_unparseable_out():
    score = metrics.judge_accuracy(
        [Verdict.CORRECT, Verdict.INCORRECT, Verdict.CORRECT, Verdict.UNPARSEABLE]
    )
    assert (score.correct, score.judged, score.unparseable) == (2, 3, 1)
    assert score.accuracy == pytest.approx(2 / 3)
    assert metrics.judge_accuracy([]).accuracy is None


def test_contradiction_accuracy_counts_only_update_items():
    def item(tests_update):
        return BenchItem(
            item_id="i",
            inputs=(BenchInput(text="t", at=datetime(2025, 1, 1, tzinfo=UTC)),),
            question="q",
            gold_answer="a",
            query_type=QueryType.FACTUAL,
            tests_update=tests_update,
        )

    score = metrics.contradiction_accuracy(
        [(item(True), Verdict.CORRECT), (item(False), Verdict.INCORRECT)]
    )
    assert (score.correct, score.judged) == (1, 1)


def test_compression_ratio():
    before = GraphStats(entities=10, active_claims=10)
    after = GraphStats(entities=5, active_claims=5)
    assert metrics.compression_ratio(before, after) == 2.0
    assert metrics.compression_ratio(before, GraphStats()) is None


def test_throughput_and_its_errors():
    assert metrics.throughput(10, 2.0) == 5.0
    assert metrics.throughput(10, 0.0) is None
    with pytest.raises(ValueError):
        metrics.throughput(-1, 1.0)
    with pytest.raises(ValueError):
        metrics.throughput(1, float("nan"))


def test_p95_latency():
    assert metrics.p95_latency([]) is None
    assert metrics.p95_latency([1.0]) == 1.0
    assert metrics.p95_latency(list(map(float, range(101)))) == pytest.approx(95.0)
    with pytest.raises(ValueError):
        metrics.p95_latency([-1.0])


def test_probe_vram_is_none_without_nvidia_smi(monkeypatch):
    monkeypatch.setattr(metrics.shutil, "which", lambda name: None)
    assert metrics.probe_vram() is None
