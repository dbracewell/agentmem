"""Resuming and overwriting a run, and the refusal to do either silently (S-036)."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from agentmem.cli import main
from agentmem.config import Settings, load_settings
from agentmem.eval import harness
from agentmem.eval.types import BenchInput, BenchItem, Verdict
from agentmem.models import QueryType

# Groups a, a, b, b and two questions without a group.
GROUPS = ("a", "a", "b", "b", None, None)
ALL = [f"q{n}" for n in range(len(GROUPS))]


def item(n: int, group: str | None, gold: str = "gold") -> BenchItem:
    return BenchItem(
        item_id=f"q{n}",
        inputs=(BenchInput(text=f"corpus {group or n}", at=datetime(2025, 1, 1, tzinfo=UTC)),),
        question=f"question {n} é",
        gold_answer=gold,
        query_type=QueryType.FACTUAL,
        group=group,
    )


class World:
    """What the fake system does, and what it was asked."""

    def __init__(self) -> None:
        self.items = [item(n, group) for n, group in enumerate(GROUPS)]
        self.kill: str | None = None
        self.fail: str | None = None
        self.ingested: list[str] = []
        self.asked: list[str] = []
        self.created = 0

    def reset(self) -> None:
        pass

    def ingest(self, items) -> None:
        self.ingested.append(items[0].text)

    def answer(self, question, as_of=None) -> str:
        qid = f"q{question.split()[1]}"
        if qid == self.kill:
            raise KeyboardInterrupt
        self.asked.append(qid)
        if qid == self.fail:
            raise RuntimeError("no answer")
        return "gold"


class Judge:
    model_id = "fake-judge"

    def judge(self, question, gold_answer, prediction) -> Verdict:
        return Verdict.CORRECT


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "cfg.toml").write_text('[embedding]\nprovider = "hashing"\n')
    state = World()

    def create_system(settings):
        state.created += 1
        return state

    monkeypatch.setitem(harness.BENCHMARKS, "locomo", lambda path, limit: iter(state.items[:limit]))
    monkeypatch.setattr(harness, "create_system", create_system)
    monkeypatch.setattr(harness, "create_judge", lambda settings: Judge())
    return state


def run(*argv: str, out: str | None = "out", config: str = "cfg.toml") -> int:
    target = [] if out is None else ["--out", out]
    return main(["eval", "locomo", "--config", config, *target, *argv])


def lines(out: str = "out") -> list[dict]:
    text = (Path(out) / "results" / "locomo.jsonl").read_text()
    return [json.loads(line) for line in text.split("\n")[:-1]]


def read(name: str, out: str = "out") -> dict:
    return json.loads((Path(out) / name).read_text())


def snapshot(out: str = "out") -> dict[str, bytes]:
    return {str(p): p.read_bytes() for p in sorted(Path(out).rglob("*")) if p.is_file()}


def kill_at(world: World, qid: str) -> None:
    world.kill = qid
    with pytest.raises(KeyboardInterrupt):
        run()
    world.kill = None
    world.asked.clear()
    world.ingested.clear()


def test_a_directory_with_a_run_is_refused_and_left_alone(world, capsys):
    assert run() == 0
    before = snapshot()
    world.created = 0

    assert run() == 2

    err = capsys.readouterr().err
    assert "--resume" in err and "--overwrite" in err
    assert snapshot() == before
    assert world.created == 0


@pytest.mark.parametrize(
    "name", ["manifest.json", "ingests.jsonl", "summary.json", "results/drift.jsonl"]
)
def test_any_file_of_a_run_counts_as_a_run(world, name):
    path = Path("out") / name
    path.parent.mkdir(parents=True)
    path.write_text("keep")

    assert run() == 2
    assert snapshot() == {str(path): b"keep"}


def test_a_directory_with_other_files_takes_a_run(world):
    Path("out").mkdir()
    Path("out/notes.txt").write_text("mine")

    assert run() == 0


def test_overwrite_replaces_the_run(world):
    assert run() == 0
    world.items = world.items[:2]

    assert run("--overwrite") == 0

    assert [line["item_id"] for line in lines()] == ["q0", "q1"]
    assert read("summary.json")["items"] == 2


def test_each_run_without_out_gets_its_own_directory(world):
    assert run(out=None) == 0
    assert run(out=None) == 0

    names = [path.name for path in Path("eval/runs").iterdir()]
    assert len(names) == 2
    assert all(name.startswith("locomo-vector_rag-20") and name.endswith("Z") for name in names)


def test_resume_needs_out_and_excludes_overwrite(world, capsys):
    assert run("--resume", out=None) == 2
    assert "--out" in capsys.readouterr().err
    with pytest.raises(SystemExit) as error:
        run("--resume", "--overwrite")
    assert error.value.code == 2


def test_resume_without_a_run_is_refused(world, capsys):
    assert run("--resume") == 2
    assert "no run to resume" in capsys.readouterr().err
    assert not Path("out").exists()


def test_the_manifest_has_the_two_hashes(world):
    assert run() == 0

    manifest = read("manifest.json")
    assert manifest["answer_config_hash"] == load_settings("cfg.toml").answer_config_hash()
    assert len(manifest["questions_hash"]) == 64


def test_only_the_judge_settings_leave_the_answer_config_hash_alone():
    base = Settings()
    judge = Settings.model_validate({"models": {"judge": {"model": "other"}}})
    synthesis = Settings.model_validate({"models": {"synthesis": {"model": "other"}}})

    assert judge.answer_config_hash() == base.answer_config_hash()
    assert judge.config_hash() != base.config_hash()
    assert synthesis.answer_config_hash() != base.answer_config_hash()


def test_a_killed_and_resumed_run_equals_an_uninterrupted_one(world):
    assert run(out="whole") == 0
    world.asked.clear()
    kill_at(world, "q3")
    path = Path("out/results/locomo.jsonl")
    # A line cut off inside a character.
    path.write_bytes(path.read_bytes() + b'{"item_id": "q3", "question": "\xc3')

    assert run("--resume") == 0

    assert world.asked == ["q3", "q4", "q5"]
    assert world.ingested == ["corpus b", "corpus 4", "corpus 5"]
    keys = ("item_id", "index", "item_hash", "question", "prediction", "attempts")
    assert [[line[k] for k in keys] for line in lines()] == [
        [line[k] for k in keys] for line in lines("whole")
    ]
    assert [line["item_id"] for line in lines()] == ALL
    summary = read("summary.json")
    assert (summary["items"], summary["answered"], summary["judge_judged"]) == (6, 6, 6)
    assert read("manifest.json")["status"] == "complete"


def test_resume_retries_errors_in_place_and_skips_finished_groups(world):
    world.fail = "q1"
    assert run() == 0
    world.fail = None
    world.asked.clear()
    world.ingested.clear()

    assert run("--resume") == 0

    assert world.asked == ["q1"]
    assert world.ingested == ["corpus a"]
    assert [line["item_id"] for line in lines()] == ALL
    assert [line["attempts"] for line in lines()] == [1, 2, 1, 1, 1, 1]
    summary = read("summary.json")
    assert (summary["items"], summary["errors"]) == (6, 0)


def test_attempts_grow_and_survive_a_kill_during_resume(world):
    world.fail = "q1"
    assert run() == 0
    assert run("--resume") == 0
    assert lines()[1]["attempts"] == 2
    world.fail, world.kill = None, "q1"
    with pytest.raises(KeyboardInterrupt):
        run("--resume")
    assert [line["item_id"] for line in lines()] == ALL
    world.kill = None

    assert run("--resume") == 0
    assert lines()[1]["attempts"] == 3


def test_resuming_a_finished_run_ingests_nothing(world):
    assert run() == 0
    before = lines()
    world.asked.clear()
    world.ingested.clear()

    assert run("--resume") == 0

    assert world.asked == world.ingested == []
    assert lines() == before


def test_judge_settings_alone_may_change(world):
    kill_at(world, "q3")
    Path("judge.toml").write_text(
        Path("cfg.toml").read_text() + '[models.judge]\nmodel = "another"\n'
    )

    assert run("--resume", config="judge.toml") == 0


@pytest.mark.parametrize(
    ("argv", "extra", "named"),
    [
        (["--limit", "4"], "", "selection"),
        (["--group", "a"], "", "selection"),
        ([], "seed = 9\n", "answer_config_hash"),
        (["--system", "agentmem"], "", "system"),
    ],
)
def test_resume_names_the_difference_and_changes_nothing(world, capsys, argv, extra, named):
    kill_at(world, "q3")
    Path("other.toml").write_text(extra + Path("cfg.toml").read_text())
    before = snapshot()
    world.created = 0
    capsys.readouterr()

    assert run("--resume", *argv, config="other.toml") == 2

    assert named in capsys.readouterr().err
    assert snapshot() == before
    assert world.created == 0


@pytest.mark.parametrize(
    ("key", "value", "named"),
    [("git_sha", "0" * 40, "git commit"), ("benchmark", "drift", "benchmark")],
)
def test_resume_refuses_another_commit_or_benchmark(world, capsys, key, value, named):
    kill_at(world, "q3")
    manifest = read("manifest.json")
    manifest[key] = value
    Path("out/manifest.json").write_text(json.dumps(manifest))
    before = snapshot()

    assert run("--resume") == 2

    assert named in capsys.readouterr().err
    assert snapshot() == before


def test_resume_refuses_a_changed_dataset(world, capsys):
    kill_at(world, "q3")
    world.items[5] = item(5, None, gold="new")

    assert run("--resume") == 2
    assert "questions_hash" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("damage", "named"),
    [
        (lambda line: {**line, "item_hash": "0" * 64}, "item_hash"),
        (lambda line: {**line, "index": -1}, "damaged"),
        (lambda line: {"item_id": line["item_id"]}, "damaged"),
        (lambda line: "not a line", "damaged"),
    ],
)
def test_resume_checks_each_kept_line(world, capsys, damage, named):
    kill_at(world, "q3")
    kept = lines()
    kept[0] = damage(kept[0])
    Path("out/results/locomo.jsonl").write_text("".join(json.dumps(line) + "\n" for line in kept))
    before = snapshot()

    assert run("--resume") == 2

    assert named in capsys.readouterr().err
    assert snapshot() == before


@pytest.mark.parametrize("flag", ["--resume", "--overwrite"])
def test_symbolic_links_are_still_refused(world, tmp_path, flag):
    assert run() == 0
    target = tmp_path / "target"
    target.write_text("keep")
    Path("out/ingests.jsonl").unlink()
    Path("out/ingests.jsonl").symlink_to(target)

    assert run(flag) == 1
    assert target.read_text() == "keep"


def test_run_benchmark_resumes_a_stream(tmp_path):
    state = World()
    out = tmp_path / "out"
    state.fail = "q2"
    harness.run_benchmark("locomo", iter(state.items), state, Judge(), Settings(), out)
    with pytest.raises(harness.RunRefused):
        harness.run_benchmark("locomo", iter(state.items), state, Judge(), Settings(), out)
    state.fail = None
    state.asked.clear()

    harness.run_benchmark("locomo", iter(state.items), state, Judge(), Settings(), out, resume=True)

    assert state.asked == ["q2"]
    assert [line["attempts"] for line in lines(str(out))] == [1, 1, 2, 1, 1, 1]
