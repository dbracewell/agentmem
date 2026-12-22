"""Additional tester verification tests for S-030 (run directories, summary, grouping)."""

import argparse
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest

from agentmem.cli import build_parser
from agentmem.config import Settings, git_dirty
from agentmem.eval import commands as eval_commands
from agentmem.eval import harness
from agentmem.eval.runs import RunDir, _open_private
from agentmem.eval.summary import summarize
from agentmem.eval.types import BenchInput, BenchItem, Verdict
from agentmem.models import QueryType

BASE_TIME = datetime(2025, 1, 1, tzinfo=UTC)


def _item(
    n: int,
    *,
    group: str | None = None,
    text: str | None = None,
    question: str | None = None,
    gold: str = "gold",
    as_of: datetime | None = None,
    tests_update: bool = False,
    category: str | None = "cat",
) -> BenchItem:
    return BenchItem(
        item_id=f"q{n}",
        inputs=(BenchInput(text=text or f"corpus {group or n}", at=BASE_TIME),),
        question=question or f"question {n}",
        gold_answer=gold,
        query_type=QueryType.FACTUAL,
        as_of=as_of,
        tests_update=tests_update,
        group=group,
        category=category,
    )


class _BasicSystem:
    def __init__(self, fail_reset_on: int | None = None) -> None:
        self.resets = 0
        self.ingests = 0
        self.fail_reset_on = fail_reset_on

    def reset(self) -> None:
        self.resets += 1
        if self.fail_reset_on == self.resets:
            raise RuntimeError("reset boom")

    def ingest(self, items) -> None:
        self.ingests += 1

    def answer(self, question: str, as_of=None) -> str:
        return "gold"


class _FixedJudge:
    model_id = "fake-judge"

    def __init__(self, verdict: Verdict = Verdict.CORRECT) -> None:
        self.verdict = verdict

    def judge(self, question: str, gold_answer: str, prediction: str) -> Verdict:
        return self.verdict


def _run(out: Path, items, system=None, judge=None, benchmark: str = "locomo"):
    return harness.run_benchmark(
        benchmark, items, system or _BasicSystem(), judge or _FixedJudge(), Settings(), out
    )


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().split("\n")[:-1]]


def test_ingests_jsonl_omits_stats_when_system_has_no_ingest_stats(tmp_path):
    system = _BasicSystem(fail_reset_on=2)
    _run(tmp_path, [_item(1, group="a"), _item(2, group="b")], system)

    records = _jsonl(tmp_path / "ingests.jsonl")
    assert len(records) == 2
    expected_keys = {"group", "item_id", "ingested", "seconds", "error"}
    assert [set(r) for r in records] == [expected_keys, expected_keys]
    assert records[0]["ingested"] is True
    assert records[0]["error"] is None
    assert records[1]["ingested"] is False
    assert records[1]["error"] == "RuntimeError: reset boom"
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["resets"] == 2
    assert summary["ingests"] == 1
    assert "extraction_chunks" not in summary
    assert "extraction_failed" not in summary


def test_ingests_jsonl_records_per_ingest_extraction_failed_deltas_and_protects_keys(tmp_path):
    class DeltaSystem(_BasicSystem):
        def __init__(self) -> None:
            super().__init__()
            self._chunks = 0
            self._failed = 0

        def ingest(self, items) -> None:
            super().ingest(items)
            self._chunks += 3 if self.ingests == 1 else 5
            self._failed += 1 if self.ingests == 1 else 2

        def ingest_stats(self) -> dict[str, int]:
            return {
                "extraction_chunks": self._chunks,
                "extraction_failed": self._failed,
                "error": 999,  # must not overwrite the standard error key
            }

    result = _run(tmp_path, [_item(1, group="a"), _item(2, group="b")], DeltaSystem())

    records = _jsonl(tmp_path / "ingests.jsonl")
    assert [r["extraction_chunks"] for r in records] == [3, 5]
    assert [r["extraction_failed"] for r in records] == [1, 2]
    assert all(r["error"] is None for r in records)
    assert result.summary["extraction_chunks"] == 8
    assert result.summary["extraction_failed"] == 3


def test_item_hash_is_stable_across_runs_and_changes_with_inputs(tmp_path):
    base = _item(1, group="g", as_of=BASE_TIME)
    _run(tmp_path / "r1", [base])
    _run(tmp_path / "r2", [base])
    h1 = _jsonl(tmp_path / "r1" / "results" / "locomo.jsonl")[0]["item_hash"]
    h2 = _jsonl(tmp_path / "r2" / "results" / "locomo.jsonl")[0]["item_hash"]
    assert h1 == h2

    variants = [
        _item(1, group="g", question="different?", as_of=BASE_TIME),
        _item(1, group="g", gold="other", as_of=BASE_TIME),
        _item(1, group="g", as_of=datetime(2025, 2, 1, tzinfo=UTC)),
        _item(1, group="g", text="different corpus", as_of=BASE_TIME),
    ]
    for idx, variant in enumerate(variants):
        out = tmp_path / f"v{idx}"
        _run(out, [variant])
        hv = _jsonl(out / "results" / "locomo.jsonl")[0]["item_hash"]
        assert hv != h1


def test_summary_rebuilds_identically_after_deletion_with_optional_fields(tmp_path):
    class RichSystem(_BasicSystem):
        def __init__(self) -> None:
            super().__init__()
            self._calls = 0

        def ingest_stats(self) -> dict[str, int]:
            return {"extraction_chunks": self.ingests * 2, "extraction_failed": self.ingests}

        def answer(self, question: str, as_of=None) -> str:
            self._calls += 1
            if self._calls == 2:
                raise RuntimeError("answer failed")
            return "gold"

        def explain(self, gold_answer: str) -> dict:
            stage = "found" if self._calls == 1 else "retrieval"
            return {"diagnosis": {"stage": stage}, "source_fallback": self._calls == 3}

    class MixedJudge(_FixedJudge):
        def __init__(self) -> None:
            super().__init__()
            self._calls = 0

        def judge(self, question: str, gold_answer: str, prediction: str) -> Verdict:
            self._calls += 1
            return Verdict.CORRECT if self._calls == 1 else Verdict.UNPARSEABLE

    items = [
        _item(1, group="a", tests_update=True),
        _item(2, group="a"),
        _item(3, group="b", tests_update=True),
    ]
    result = _run(tmp_path, items, RichSystem(), MixedJudge())
    summary_path = tmp_path / "summary.json"
    original = json.loads(summary_path.read_text())
    assert original == result.summary

    summary_path.unlink()
    rebuilt = summarize(RunDir(tmp_path))
    assert rebuilt == original
    assert rebuilt["extraction_chunks"] == 4
    assert rebuilt["extraction_failed"] == 2
    assert rebuilt["diagnosis_stages"] == {"found": 1, "retrieval": 1}
    assert rebuilt["source_fallback_answers"] == 1
    assert rebuilt["judge_correct"] == 1
    assert rebuilt["judge_unparseable"] == 1
    assert rebuilt["contradiction_judged"] == 1
    assert rebuilt["errors"] == 1


def test_run_dir_readers_and_order_results_refuse_symlinks(tmp_path):
    run = RunDir(tmp_path / "run")
    run.start({"benchmark": "locomo", "system": "fake"})
    run.append_result({"index": 0, "item_id": "q1"})
    run.append_ingest({"group": None, "item_id": "q1", "ingested": True, "seconds": 0.0})
    target = tmp_path / "target"
    target.write_text('{"benchmark": "locomo"}\n')

    for name, action in [
        ("manifest.json", run.read_manifest),
        ("ingests.jsonl", run.read_ingests),
        ("results/locomo.jsonl", run.read_results),
        ("results/locomo.jsonl", run.order_results),
    ]:
        path = run.path / name
        backup = path.read_text()
        path.unlink()
        path.symlink_to(target)
        try:
            with pytest.raises(OSError, match="symbolic link"):
                action()
        finally:
            path.unlink()
            path.write_text(backup)


def test_start_refuses_broken_symlink_without_creating_target(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    missing_target = tmp_path / "does_not_exist"
    (out / "manifest.json").symlink_to(missing_target)

    with pytest.raises(OSError, match="symbolic link"):
        RunDir(out).start({"benchmark": "locomo"})

    assert not missing_target.exists()


def test_open_private_uses_nofollow_and_mode_0644(tmp_path, monkeypatch):
    path = tmp_path / "file.jsonl"
    seen: list[tuple[int, int]] = []
    real_open = os.open

    def spy_open(p, flags, mode=0o777, **kwargs):
        if Path(p) == path:
            seen.append((flags, mode))
        return real_open(p, flags, mode, **kwargs)

    monkeypatch.setattr(os, "open", spy_open)
    with _open_private(path, os.O_TRUNC) as handle:
        handle.write("{}\n")

    assert len(seen) == 1
    flags, mode = seen[0]
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    assert (flags & nofollow) == nofollow
    assert mode == 0o644


def test_add_commands_adds_only_eval_subcommands():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")
    eval_commands.add_commands(sub)
    assert {"eval-sample", "eval-agreement"} <= set(sub.choices)
    assert all(name.startswith("eval-") for name in sub.choices)

    root = build_parser()
    sub_actions = [a for a in root._actions if isinstance(a, argparse._SubParsersAction)]
    assert len(sub_actions) == 1
    assert set(sub.choices) <= set(sub_actions[0].choices)


def test_git_dirty_tracks_clean_ignored_and_dirty_states(tmp_path, monkeypatch):
    subprocess.run(["git", "init", str(tmp_path)], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(tmp_path), "config", "user.email", "test@example.com"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(tmp_path), "config", "user.name", "Test"],
        check=True,
        capture_output=True,
    )
    (tmp_path / ".gitignore").write_text("ignored.txt\n")
    (tmp_path / "tracked.txt").write_text("hello\n")
    subprocess.run(
        ["git", "-C", str(tmp_path), "add", ".gitignore", "tracked.txt"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(tmp_path), "commit", "-m", "init"],
        check=True,
        capture_output=True,
    )
    monkeypatch.chdir(tmp_path)

    assert git_dirty() is False

    (tmp_path / "ignored.txt").write_text("ignored\n")
    assert git_dirty() is False

    (tmp_path / "tracked.txt").write_text("changed\n")
    assert git_dirty() is True
