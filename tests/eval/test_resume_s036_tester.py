"""Extra verification tests for run resume and overwrite safety (S-036)."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from agentmem.cli import main
from agentmem.config import Settings
from agentmem.eval import harness
from agentmem.eval.types import BenchInput, BenchItem, Verdict
from agentmem.models import QueryType


def make_item(n: int, group: str | None = None, *, gold: str = "gold") -> BenchItem:
    return BenchItem(
        item_id=f"q{n}",
        inputs=(BenchInput(text=f"corpus {group or n}", at=datetime(2025, 1, 1, tzinfo=UTC)),),
        question=f"question {n} é",
        gold_answer=gold,
        query_type=QueryType.FACTUAL,
        group=group,
    )


class FakeSystem:
    def __init__(self, items: list[BenchItem]) -> None:
        self.items = items
        self.kill_answer: str | None = None
        self.fail_answers: set[str] = set()
        self.fail_ingest: set[str] = set()
        self.ingested: list[str] = []
        self.asked: list[str] = []

    def reset(self) -> None:
        pass

    def ingest(self, items) -> None:
        corpus = items[0].text
        self.ingested.append(corpus)
        if corpus in self.fail_ingest:
            raise RuntimeError(f"ingest failed for {corpus}")

    def answer(self, question, as_of=None) -> str:
        qid = f"q{question.split()[1]}"
        if qid == self.kill_answer:
            raise KeyboardInterrupt
        self.asked.append(qid)
        if qid in self.fail_answers:
            raise RuntimeError(f"answer failed for {qid}")
        return "gold"


class FakeJudge:
    model_id = "fake-judge"

    def judge(self, question, gold_answer, prediction) -> Verdict:
        return Verdict.CORRECT


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "cfg.toml").write_text('[embedding]\nprovider = "hashing"\n')
    items = [
        make_item(0, "a"),
        make_item(1, "a"),
        make_item(2, "a"),
        make_item(3, "b"),
        make_item(4, "b"),
    ]
    state = FakeSystem(items)
    monkeypatch.setitem(harness.BENCHMARKS, "locomo", lambda path, limit: iter(state.items[:limit]))
    monkeypatch.setattr(harness, "create_system", lambda settings: state)
    monkeypatch.setattr(harness, "create_judge", lambda settings: FakeJudge())
    return state


def run_cli(*argv: str, out: str | None = "out", config: str = "cfg.toml") -> int:
    target = [] if out is None else ["--out", out]
    return main(["eval", "locomo", "--config", config, *target, *argv])


def read_lines(path: Path) -> list[dict]:
    raw = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in raw.split("\n")[:-1]]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def snapshot(out: str = "out") -> dict[str, bytes]:
    return {str(p): p.read_bytes() for p in sorted(Path(out).rglob("*")) if p.is_file()}


def test_default_out_uses_system_flag(env):
    assert run_cli("--system", "agentmem", out=None) == 0

    (out,) = Path("eval/runs").iterdir()
    assert out.name.startswith("locomo-agentmem-20") and out.name.endswith("Z")
    assert read_json(out / "manifest.json")["system"] == "agentmem"


def test_resume_drops_cutoff_utf8_line_in_ingests_jsonl(env):
    env.kill_answer = "q3"
    with pytest.raises(KeyboardInterrupt):
        run_cli()
    env.kill_answer = None
    env.ingested.clear()
    env.asked.clear()

    ingests = Path("out/ingests.jsonl")
    before_bytes = ingests.read_bytes()
    ingests.write_bytes(before_bytes + b'{"group": "b", "note": "\xc3')

    assert run_cli("--resume") == 0

    records = read_lines(ingests)
    assert [record["group"] for record in records] == ["a", "b", "b"]
    assert read_json(Path("out/summary.json"))["items"] == 5


def test_resume_after_hard_kill_without_seconds_or_summary(env):
    env.kill_answer = "q3"
    with pytest.raises(KeyboardInterrupt):
        run_cli()
    env.kill_answer = None

    manifest_path = Path("out/manifest.json")
    manifest = read_json(manifest_path)
    manifest["status"] = "running"
    manifest["seconds"] = None
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    Path("out/summary.json").unlink(missing_ok=True)

    assert run_cli("--resume") == 0

    finished = read_json(manifest_path)
    assert finished["status"] == "complete"
    assert finished["seconds"] is None
    summary = read_json(Path("out/summary.json"))
    assert summary["items"] == 5
    assert summary["throughput_items_per_second"] is None


def test_resume_removes_stale_summary_if_interrupted_again(env):
    env.fail_answers = {"q0"}
    assert run_cli() == 0
    assert Path("out/summary.json").is_file()

    env.fail_answers.clear()
    env.kill_answer = "q0"
    with pytest.raises(KeyboardInterrupt):
        run_cli("--resume")

    assert not Path("out/summary.json").exists()
    assert read_json(Path("out/manifest.json"))["status"] == "incomplete"


def test_resume_restores_dataset_order_and_deduplicates_summary(env):
    assert run_cli() == 0
    results = Path("out/results/locomo.jsonl")
    all_lines = results.read_text(encoding="utf-8").split("\n")[:-1]
    # Keep indices 4, 2, 0 in reverse order; indices 1 and 3 are missing.
    kept = [all_lines[4], all_lines[2], all_lines[0]]
    results.write_text("".join(f"{line}\n" for line in kept), encoding="utf-8")
    env.asked.clear()
    env.ingested.clear()

    assert run_cli("--resume") == 0

    assert env.asked == ["q1", "q3"]
    assert env.ingested == ["corpus a", "corpus b"]
    rows = read_lines(results)
    assert [row["item_id"] for row in rows] == ["q0", "q1", "q2", "q3", "q4"]
    assert [row["index"] for row in rows] == [0, 1, 2, 3, 4]
    summary = read_json(Path("out/summary.json"))
    assert (summary["items"], summary["answered"], summary["errors"]) == (5, 5, 0)


def test_resume_allows_all_judge_fields_but_refuses_synthesis_change(env, capsys):
    env.kill_answer = "q3"
    with pytest.raises(KeyboardInterrupt):
        run_cli()
    env.kill_answer = None

    judge_cfg = Path("judge.toml")
    judge_cfg.write_text(
        '[embedding]\nprovider = "hashing"\n'
        "[models.judge]\n"
        'model = "other-judge"\n'
        'base_url = "https://example.invalid/v1"\n'
        'api_key = "sk-test"\n'
        "temperature = 0.2\n"
        "max_tokens = 256\n"
        'extra_body = { reasoning = { effort = "low" } }\n'
    )
    assert run_cli("--resume", config="judge.toml") == 0

    # Now try resuming with a changed synthesis model on a fresh partial run.
    env.kill_answer = "q3"
    with pytest.raises(KeyboardInterrupt):
        run_cli(out="out2")
    env.kill_answer = None
    synth_cfg = Path("synth.toml")
    synth_cfg.write_text(
        '[embedding]\nprovider = "hashing"\n[models.synthesis]\nmodel = "different-synth"\n'
    )
    before = snapshot("out2")
    capsys.readouterr()

    assert run_cli("--resume", out="out2", config="synth.toml") == 2
    assert "answer_config_hash" in capsys.readouterr().err
    assert snapshot("out2") == before


@pytest.mark.parametrize(
    ("first_argv", "second_argv"),
    [
        (["--sample", "3", "--seed", "1"], ["--sample", "3", "--seed", "2"]),
        (["--sample", "3", "--seed", "1"], ["--sample", "4", "--seed", "1"]),
        (["--sample", "3", "--seed", "1"], []),
    ],
)
def test_resume_refuses_sample_or_seed_selection_change(env, capsys, first_argv, second_argv):
    assert run_cli(*first_argv) == 0
    before = snapshot()
    capsys.readouterr()

    assert run_cli("--resume", *second_argv) == 2
    assert "selection" in capsys.readouterr().err
    assert snapshot() == before


def test_resume_after_ingest_failure_retries_group_once(env):
    env.fail_ingest = {"corpus a"}
    assert run_cli() == 0
    assert read_json(Path("out/summary.json"))["errors"] == 3

    env.fail_ingest.clear()
    env.asked.clear()
    env.ingested.clear()

    assert run_cli("--resume") == 0

    assert env.ingested == ["corpus a"]
    assert env.asked == ["q0", "q1", "q2"]
    rows = read_lines(Path("out/results/locomo.jsonl"))
    assert [row["attempts"] for row in rows] == [2, 2, 2, 1, 1]
    summary = read_json(Path("out/summary.json"))
    assert (summary["items"], summary["answered"], summary["errors"]) == (5, 5, 0)


def test_resume_group_with_errored_answered_and_open_item_ingests_once(env):
    env.fail_answers = {"q0"}
    env.kill_answer = "q2"
    with pytest.raises(KeyboardInterrupt):
        run_cli()
    env.fail_answers.clear()
    env.kill_answer = None
    env.asked.clear()
    env.ingested.clear()

    assert run_cli("--resume") == 0

    assert env.ingested == ["corpus a", "corpus b"]
    assert env.asked == ["q0", "q2", "q3", "q4"]
    rows = read_lines(Path("out/results/locomo.jsonl"))
    assert [row["attempts"] for row in rows] == [2, 1, 1, 1, 1]
    assert read_json(Path("out/summary.json"))["items"] == 5


def test_resume_checks_item_hash_on_errored_line(env, capsys):
    env.fail_answers = {"q1"}
    assert run_cli() == 0
    results = Path("out/results/locomo.jsonl")
    rows = read_lines(results)
    rows[1]["item_hash"] = "f" * 64
    results.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    before = snapshot()
    capsys.readouterr()

    assert run_cli("--resume") == 2
    assert "item_hash" in capsys.readouterr().err
    assert snapshot() == before


def test_resume_of_stream_run_without_questions_hash_still_checks_item_hash(tmp_path):
    items = [make_item(0, "a"), make_item(1, "a")]
    state = FakeSystem(items)
    out = tmp_path / "out"
    harness.run_benchmark("locomo", iter(items), state, FakeJudge(), Settings(), out)
    assert read_json(out / "manifest.json")["questions_hash"] is None

    changed = [make_item(0, "a", gold="different"), make_item(1, "a")]
    with pytest.raises(harness.RunRefused, match="item_hash"):
        harness.run_benchmark(
            "locomo", iter(changed), state, FakeJudge(), Settings(), out, resume=True
        )
