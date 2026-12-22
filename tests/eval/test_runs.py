"""The run directory: what is written when, and what is rebuilt from it (S-030)."""

import json
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest

from agentmem.cli import main
from agentmem.config import Settings, git_dirty
from agentmem.eval import harness
from agentmem.eval.runs import RunDir
from agentmem.eval.summary import summarize
from agentmem.eval.types import BenchInput, BenchItem, Verdict
from agentmem.models import QueryType


def item(n: int, group: str | None = None, text: str | None = None) -> BenchItem:
    return BenchItem(
        item_id=f"q{n}",
        inputs=(
            BenchInput(text=text or f"corpus {group or n}", at=datetime(2025, 1, 1, tzinfo=UTC)),
        ),
        question=f"question {n}",
        gold_answer="gold",
        query_type=QueryType.FACTUAL,
        group=group,
        category="cat",
    )


class System:
    def __init__(self) -> None:
        self.ingests = 0
        self.chunks = 0

    def reset(self) -> None:
        pass

    def ingest(self, items) -> None:
        self.ingests += 1
        self.chunks += self.ingests

    def ingest_stats(self) -> dict[str, int]:
        return {"extraction_chunks": self.chunks, "extraction_failed": 0}

    def answer(self, question, as_of=None) -> str:
        return "gold"


class Judge:
    model_id = "fake-judge"

    def judge(self, question, gold_answer, prediction) -> Verdict:
        return Verdict.CORRECT


def run(out: Path, items, system=None, judge=None, benchmark="locomo"):
    return harness.run_benchmark(
        benchmark, items, system or System(), judge or Judge(), Settings(), out
    )


def jsonl(path: Path) -> list[dict]:
    return [json.loads(text) for text in path.read_text().split("\n")[:-1]]


def manifest(out: Path) -> dict:
    return json.loads((out / "manifest.json").read_text())


def test_a_group_is_ingested_once_and_ungrouped_items_each_time(tmp_path):
    system = System()
    items = [item(1, "a"), item(2, "a"), item(3, "b"), item(4), item(5, text="corpus 4")]
    result = run(tmp_path, items, system)

    assert system.ingests == 4
    records = jsonl(tmp_path / "ingests.jsonl")
    assert [(r["group"], r["item_id"]) for r in records] == [
        ("a", None),
        ("b", None),
        (None, "q4"),
        (None, "q5"),
    ]
    assert [r["extraction_chunks"] for r in records] == [1, 2, 3, 4]
    assert all(r["error"] is None and r["seconds"] >= 0 for r in records)
    assert result.summary["extraction_chunks"] == 10
    assert result.summary["ingests"] == 4


def test_a_failed_ingest_is_recorded_with_its_error(tmp_path):
    class Broken(System):
        def ingest(self, items) -> None:
            raise RuntimeError("no ingest")

    run(tmp_path, [item(1, "a")], Broken())

    (record,) = jsonl(tmp_path / "ingests.jsonl")
    assert record["error"] == "RuntimeError: no ingest"


def test_different_inputs_in_one_group_stop_the_run(tmp_path):
    with pytest.raises(harness.EvalError, match="different inputs"):
        run(tmp_path, [item(1, "a"), item(2, "a", text="other")])

    assert manifest(tmp_path)["status"] == "incomplete"
    assert len(jsonl(tmp_path / "results" / "locomo.jsonl")) == 1
    assert not (tmp_path / "summary.json").exists()


def test_a_group_that_returns_with_other_inputs_stops_the_run(tmp_path):
    items = [item(1, "a"), item(2, "b"), item(3, "a", text="other")]
    with pytest.raises(harness.EvalError):
        run(tmp_path, items)


def test_the_cli_exits_1_on_different_inputs_in_a_group(tmp_path, monkeypatch, capsys):
    items = [item(1, "a"), item(2, "a", text="other")]
    monkeypatch.setitem(harness.BENCHMARKS, "locomo", lambda path, limit: iter(items))
    monkeypatch.setattr(harness, "create_system", lambda settings: System())
    monkeypatch.setattr(harness, "create_judge", lambda settings: Judge())
    monkeypatch.chdir(tmp_path)

    assert main(["eval", "locomo", "--out", str(tmp_path / "out")]) == 1
    assert "different inputs" in capsys.readouterr().err


def test_latency_covers_only_the_answer(tmp_path):
    class SlowIngest(System):
        def ingest(self, items) -> None:
            time.sleep(0.3)

    class SlowJudge(Judge):
        def judge(self, question, gold_answer, prediction) -> Verdict:
            time.sleep(0.3)
            return Verdict.CORRECT

    run(tmp_path, [item(1)], SlowIngest(), SlowJudge())

    (line,) = jsonl(tmp_path / "results" / "locomo.jsonl")
    assert line["latency_seconds"] < 0.25


def test_each_line_is_on_disk_and_the_run_is_running_while_it_goes(tmp_path):
    seen = []

    class Watching(System):
        def answer(self, question, as_of=None) -> str:
            path = tmp_path / "results" / "locomo.jsonl"
            seen.append((len(jsonl(path)), manifest(tmp_path)["status"]))
            return "gold"

    run(tmp_path, [item(1, "a"), item(2, "a"), item(3, "a")], Watching())

    assert seen == [(0, "running"), (1, "running"), (2, "running")]
    assert manifest(tmp_path)["status"] == "complete"
    assert manifest(tmp_path)["git_dirty"] in (True, False, None)


def test_an_interrupted_run_is_incomplete_and_keeps_its_lines(tmp_path):
    class Interrupted(System):
        def answer(self, question, as_of=None) -> str:
            if question == "question 2":
                raise KeyboardInterrupt
            return "gold"

    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, [item(1), item(2)], Interrupted())

    assert manifest(tmp_path)["status"] == "incomplete"
    assert len(jsonl(tmp_path / "results" / "locomo.jsonl")) == 1


def test_lines_have_the_new_keys(tmp_path):
    run(tmp_path, [item(1, "a"), item(2)])

    first, second = jsonl(tmp_path / "results" / "locomo.jsonl")
    assert (first["index"], first["group"], first["cluster"], first["category"]) == (
        0,
        "a",
        "a",
        "cat",
    )
    assert (second["index"], second["group"], second["cluster"]) == (1, None, "q2")
    assert first["item_hash"] != second["item_hash"]
    assert len(first["item_hash"]) == 64


def test_drift_is_one_cluster(tmp_path):
    run(tmp_path, [item(1), item(2)], benchmark="drift")

    lines = jsonl(tmp_path / "results" / "drift.jsonl")
    assert [line["cluster"] for line in lines] == ["drift", "drift"]


def test_results_are_put_in_dataset_order(tmp_path):
    out = RunDir(tmp_path)
    out.start({"benchmark": "locomo"})
    out.append_result({"index": 1, "text": "a\u2028b"})
    out.append_result({"index": 0, "text": "c"})
    before = (tmp_path / "results" / "locomo.jsonl").read_text().split("\n")[:-1]

    out.order_results()

    after = (tmp_path / "results" / "locomo.jsonl").read_text().split("\n")[:-1]
    assert after == before[::-1]
    assert list((tmp_path / "results").iterdir()) == [tmp_path / "results" / "locomo.jsonl"]


def test_the_summary_is_rebuilt_from_the_files_and_skips_a_cut_off_line(tmp_path):
    result = run(tmp_path, [item(1, "a"), item(2, "a")])

    assert summarize(RunDir(tmp_path)) == result.summary
    assert json.loads((tmp_path / "summary.json").read_text()) == result.summary
    with (tmp_path / "results" / "locomo.jsonl").open("a") as file:
        file.write('{"item_id": "q3"')
    assert summarize(RunDir(tmp_path)) == result.summary


@pytest.mark.parametrize(
    "name",
    ["manifest.json", "ingests.jsonl", "summary.json", "results/locomo.jsonl", "results"],
)
def test_symbolic_links_are_refused_before_anything_changes(tmp_path, name):
    out = tmp_path / "out"
    (out / "results").mkdir(parents=True)
    target = tmp_path / "target"
    if name == "results":
        (out / "results").rmdir()
        target.mkdir()
    else:
        target.write_text("keep")
    (out / name).symlink_to(target)
    system = System()

    with pytest.raises(OSError, match="symbolic link"):
        run(out, [item(1)], system)

    assert system.ingests == 0
    if name == "results":
        assert list(target.iterdir()) == []
    else:
        assert target.read_text() == "keep"


def test_a_link_that_appears_during_the_run_is_not_written_through(tmp_path):
    out = tmp_path / "out"
    target = tmp_path / "target"
    target.write_text("keep")

    class Swapping(System):
        def answer(self, question, as_of=None) -> str:
            path = out / "results" / "locomo.jsonl"
            path.unlink()
            path.symlink_to(target)
            return "gold"

    with pytest.raises(OSError, match="symbolic link"):
        run(out, [item(1)], Swapping())

    assert target.read_text() == "keep"
    assert manifest(out)["status"] == "incomplete"


@pytest.mark.parametrize("name", ["..", "a/b", ""])
def test_a_benchmark_name_cannot_leave_the_results_directory(tmp_path, name):
    with pytest.raises(ValueError):
        RunDir(tmp_path).results_path(name)


def test_git_dirty_is_unknown_outside_a_repository(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))

    assert git_dirty() is None
