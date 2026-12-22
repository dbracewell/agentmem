"""Additional acceptance tests for S-039 (``eval-compare``)."""

import json
import math
from pathlib import Path
from typing import Any

import pytest

from agentmem.cli import main
from agentmem.config import Settings
from agentmem.eval import compare, harness
from agentmem.eval.runs import RunDir
from agentmem.eval.types import BenchInput, BenchItem, Verdict
from agentmem.models import QueryType


def _line(item: str, cluster: str = "a", verdict: str | None = "correct", **changes: Any) -> dict:
    line = {
        "item_id": item,
        "index": 0,
        "item_hash": f"hash-{item}",
        "cluster": cluster,
        "query_type": "single_hop",
        "category": "temporal",
        "tests_update": False,
        "verdict": verdict,
        "token_f1": 0.5,
        "latency_seconds": 1.0,
        "usage": {"synthesis": {"calls": 1, "prompt_tokens": 10, "completion_tokens": 2}},
        "error": None,
        "judge_error": None,
    }
    return {**line, **changes}


def _run(
    path: Path,
    lines: list[dict],
    *,
    ingests: list[dict] | None = None,
    drop_manifest_keys: tuple[str, ...] = (),
    **manifest: Any,
) -> Path:
    meta = {
        "benchmark": "locomo",
        "system": path.name,
        "status": "complete",
        "git_sha": "a" * 40,
        "git_dirty": False,
        "model_ids": {"embedding": "hashing:x", "synthesis": "m", "judge": "j"},
        "judge": {"model": "j"},
        **manifest,
    }
    for key in drop_manifest_keys:
        meta.pop(key, None)
    run = RunDir(path)
    run.start(meta)
    for line in lines:
        run.append_result(line)
    for record in (
        [{"seconds": 3.0, "usage": {"extraction": {"calls": 4, "prompt_tokens": 80}}}]
        if ingests is None
        else ingests
    ):
        run.append_ingest(record)
    return path


def test_paired_estimate_edge_cases_and_invalid_df() -> None:
    assert compare.paired_estimate([]) == compare.Estimate(0, 0, None, None, None)
    one = compare.paired_estimate([("c", 0.25), ("c", 0.75)])
    assert one == compare.Estimate(2, 1, 0.5, None, None)
    same = compare.paired_estimate([("a", 0.0), ("b", 0.0), ("c", 0.0)])
    assert same == compare.Estimate(3, 3, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="at least 1"):
        compare.t_quantile(0)


def test_judge_comparison_opaque_objects_and_model_ids_fallback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Reordered nested keys in an opaque judge object are equal.
    base = _run(
        tmp_path / "base",
        [_line("q0")],
        judge={"model": "j", "params": {"a": 1, "b": [2, 3]}},
    )
    same = _run(
        tmp_path / "same",
        [_line("q0")],
        judge={"params": {"b": [2, 3], "a": 1}, "model": "j"},
        model_ids={
            "embedding": "hashing:x",
            "synthesis": "m",
            "synthesis_host": "other-host",
            "judge": "different-model-id",
            "judge_host": "other-judge-host",
        },
    )
    assert main(["eval-compare", str(base), str(same)]) == 0
    assert "**Warning:**" not in capsys.readouterr().out

    # Different nested value in opaque judge object is refused with exit 2.
    diff = _run(
        tmp_path / "diff",
        [_line("q0")],
        judge={"model": "j", "params": {"a": 1, "b": [2, 4]}},
    )
    assert main(["eval-compare", str(base), str(diff)]) == 2
    assert "judge differs" in capsys.readouterr().err

    # Present in base, absent in other is refused with exit 2.
    absent = _run(tmp_path / "absent", [_line("q0")], drop_manifest_keys=("judge",))
    assert main(["eval-compare", str(base), str(absent)]) == 2
    assert "judge differs" in capsys.readouterr().err

    # Both without top-level judge fall back to (model_ids.judge, model_ids.judge_host).
    fb_base = _run(
        tmp_path / "fb_base",
        [_line("q0")],
        drop_manifest_keys=("judge",),
        model_ids={"embedding": "hashing:x", "synthesis": "m", "judge": "j", "judge_host": "h1"},
    )
    fb_same = _run(
        tmp_path / "fb_same",
        [_line("q0")],
        drop_manifest_keys=("judge",),
        model_ids={"embedding": "hashing:x", "synthesis": "m", "judge": "j", "judge_host": "h1"},
    )
    fb_host = _run(
        tmp_path / "fb_host",
        [_line("q0")],
        drop_manifest_keys=("judge",),
        model_ids={"embedding": "hashing:x", "synthesis": "m", "judge": "j", "judge_host": "h2"},
    )
    assert main(["eval-compare", str(fb_base), str(fb_same)]) == 0
    capsys.readouterr()
    assert main(["eval-compare", str(fb_base), str(fb_host)]) == 2
    assert "judge differs" in capsys.readouterr().err


def test_base_unfinished_or_missing_status_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base_running = _run(tmp_path / "base_running", [_line("q0")], status="running")
    other = _run(tmp_path / "other", [_line("q0")])
    assert main(["eval-compare", str(base_running), str(other)]) == 2
    assert "unfinished questions" in capsys.readouterr().err

    base_no_status = _run(
        tmp_path / "base_no_status", [_line("q0")], drop_manifest_keys=("status",)
    )
    assert main(["eval-compare", str(base_no_status), str(other)]) == 2
    assert "unfinished questions" in capsys.readouterr().err


def test_git_dirty_and_unknown_sha_only_warn(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _run(tmp_path / "base", [_line("q0")], git_sha="unknown", git_dirty=False)
    other = _run(tmp_path / "other", [_line("q0")], git_sha="unknown", git_dirty=True)
    assert main(["eval-compare", str(base), str(other)]) == 0
    out = capsys.readouterr().out
    assert "**Warning:** the code version is unknown." in out
    assert "**Warning:** the code versions may differ: a run had uncommitted changes." in out


def test_markdown_contains_all_tables_unjudged_base_error_and_costs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base_lines = [
        _line(
            "q0",
            "a",
            verdict=None,
            category=None,
            error="timeout",
            token_f1=None,
            latency_seconds=None,
            usage=None,
        ),
        _line("q1", "b", verdict=None, category=None, usage=None),
    ]
    run_lines = [
        _line(
            "q0",
            "a",
            verdict="correct",
            category=None,
            latency_seconds=2.0,
            usage={"synthesis": {"calls": 2, "prompt_tokens": 20, "calls_without_usage": 1}},
        ),
        _line("q1", "b", verdict="correct", category=None, latency_seconds=4.0, usage=None),
    ]
    base = _run(
        tmp_path / "base",
        base_lines,
        ingests=[{"seconds": 1.5, "usage": None}],
    )
    other = _run(
        tmp_path / "other",
        run_lines,
        ingests=[
            {
                "seconds": 2.5,
                "usage": {
                    "extraction": {
                        "calls": 3,
                        "prompt_tokens": 30,
                        "completion_tokens": 10,
                        "calls_without_usage": 2,
                    }
                },
            }
        ],
    )
    assert main(["eval-compare", str(base), str(other)]) == 0
    out = capsys.readouterr().out

    # All three tables appear with G beside 95% interval.
    assert "### Judge accuracy (questions with a verdict in both runs)" in out
    assert "### Judge accuracy with system errors counted as wrong" in out
    assert "### Token F1 (questions scored in both runs)" in out
    assert (
        out.count(
            "| questions | N | G | base accuracy | run accuracy | difference | 95% interval "
            "| wins | losses |"
        )
        == 2
    )
    assert "| questions | N | G | base F1 | run F1 | difference | 95% interval |" in out
    assert "| tests\\_update | 0 | 0 | n/a | n/a | n/a | none: fewer than 2 clusters |" in out
    # Category None is not rendered as a category row.
    assert "category:" not in out

    # Errors and unjudged are listed per run; base error vs run correct is a win.
    assert "- base: errors 1 (q0); judge errors 0; unreadable verdicts 0; not judged 1 (q1)" in out
    assert "- run 1: errors 0; judge errors 0; unreadable verdicts 0; not judged 0" in out
    comparison = compare.compare(RunDir(base), [RunDir(other)])
    assert comparison.runs[0].accuracy[0].estimate.n == 0
    wrong = comparison.runs[0].errors_as_wrong[0]
    assert (wrong.estimate.n, wrong.wins, wrong.losses) == (1, 1, 0)

    # Costs table reflects missing usage as n/a and sums calls_without_usage.
    assert "| base | 1.5 | 1.000 | 1.000 | n/a | n/a | n/a | n/a | 0 |" in out
    assert "| run 1 | 2.5 | 3.000 | 3.900 | 1.50 | 20.0 | 1.00 | 10.0 | 3 |" in out


def test_long_error_list_is_truncated_in_markdown(tmp_path: Path) -> None:
    ids = [f"q{i:02d}" for i in range(25)]
    base = _run(tmp_path / "base", [_line(i) for i in ids])
    other = _run(
        tmp_path / "other",
        [_line(i, verdict=None, error="boom", token_f1=None, latency_seconds=None) for i in ids],
    )
    text = compare.render_markdown(compare.compare(RunDir(base), [RunDir(other)]))
    assert "errors 25 (" in text
    assert ", and 5 more)" in text


@pytest.mark.parametrize(
    "damage",
    [
        "missing-base",
        "no-manifest",
        "list-manifest",
        "no-ingests",
        "bad-ingests-key",
        "bad-verdict",
        "negative-f1",
        "nan-latency",
        "results-dir-symlink",
        "traversal-benchmark",
    ],
)
def test_additional_unreadable_runs_exit_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], damage: str
) -> None:
    base = _run(tmp_path / "base", [_line("q0")])
    other = _run(tmp_path / "other", [_line("q0")])
    if damage == "missing-base":
        base = tmp_path / "no-such-base"
    elif damage == "no-manifest":
        (other / "manifest.json").unlink()
    elif damage == "list-manifest":
        (other / "manifest.json").write_text("[]\n")
    elif damage == "no-ingests":
        (other / "ingests.jsonl").unlink()
    elif damage == "bad-ingests-key":
        (other / "ingests.jsonl").write_text("{}\n")
    elif damage == "bad-verdict":
        results = other / "results" / "locomo.jsonl"
        results.write_text(json.dumps(_line("q0", verdict="maybe")) + "\n")
    elif damage == "negative-f1":
        results = other / "results" / "locomo.jsonl"
        results.write_text(json.dumps(_line("q0", token_f1=-0.1)) + "\n")
    elif damage == "nan-latency":
        results = other / "results" / "locomo.jsonl"
        results.write_text(json.dumps(_line("q0", latency_seconds=math.nan)) + "\n")
    elif damage == "results-dir-symlink":
        moved = tmp_path / "moved-results"
        (other / "results").rename(moved)
        (other / "results").symlink_to(moved)
    else:
        (other / "manifest.json").write_text(
            json.dumps({"benchmark": "../escape", "system": "x", "status": "complete"}) + "\n"
        )

    assert main(["eval-compare", str(base), str(other)]) == 1
    assert "cannot read run" in capsys.readouterr().err


def test_eval_compare_works_on_real_harness_runs(tmp_path: Path) -> None:
    from datetime import UTC, datetime

    class FakeSystem:
        def __init__(self, answers: dict[str, str]) -> None:
            self._answers = answers

        def reset(self) -> None:
            pass

        def ingest(self, inputs: Any) -> None:
            pass

        def answer(self, question: str, as_of: Any = None) -> str:
            return self._answers[question]

    class ExactJudge:
        model_id = "exact-judge"

        def judge(self, question: str, gold_answer: str, prediction: str) -> Verdict:
            return Verdict.CORRECT if prediction == gold_answer else Verdict.INCORRECT

    t0 = datetime(2025, 1, 1, tzinfo=UTC)
    items = [
        BenchItem(
            item_id="i1",
            inputs=(BenchInput(text="Alice lives in Rome.", at=t0),),
            question="Where does Alice live?",
            gold_answer="Rome",
            query_type=QueryType.FACTUAL,
            group="g1",
            category="cat_a",
        ),
        BenchItem(
            item_id="i2",
            inputs=(BenchInput(text="Bob moved to Berlin.", at=t0),),
            question="Where does Bob live?",
            gold_answer="Berlin",
            query_type=QueryType.TEMPORAL,
            tests_update=True,
            group="g2",
            category="cat_b",
        ),
    ]
    settings = Settings()
    base = tmp_path / "run_base"
    cand = tmp_path / "run_cand"
    harness.run_benchmark(
        "locomo",
        items,
        FakeSystem({"Where does Alice live?": "Rome", "Where does Bob live?": "Munich"}),
        ExactJudge(),
        settings,
        base,
        system_name="base",
    )
    harness.run_benchmark(
        "locomo",
        items,
        FakeSystem({"Where does Alice live?": "Rome", "Where does Bob live?": "Berlin"}),
        ExactJudge(),
        settings,
        cand,
        system_name="cand",
    )
    out_json = tmp_path / "cmp.json"
    assert main(["eval-compare", str(base), str(cand), "--json", str(out_json)]) == 0
    payload = json.loads(out_json.read_text())
    overall = payload["runs"][0]["accuracy"][0]
    assert overall["base"] == pytest.approx(0.5)
    assert overall["run"] == pytest.approx(1.0)
    assert overall["estimate"]["n"] == 2
    assert overall["estimate"]["clusters"] == 2
    assert overall["wins"] == 1
    assert overall["losses"] == 0
