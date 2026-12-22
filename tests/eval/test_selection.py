import hashlib
import json
import tomllib
import weakref
from datetime import UTC, datetime
from pathlib import Path

import pytest

from agentmem.cli import main
from agentmem.eval import harness, selection
from agentmem.eval.selection import SelectionError, select
from agentmem.eval.types import BenchInput, BenchItem, Verdict
from agentmem.models import QueryType

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures" / "eval_memory"
AT = datetime(2024, 1, 1, tzinfo=UTC)


def item(item_id, group=None):
    return BenchItem(
        item_id=item_id,
        inputs=(BenchInput(text=f"text of {group or item_id}", at=AT),),
        question="q?",
        gold_answer="a",
        query_type=QueryType.FACTUAL,
        group=group,
    )


ITEMS = [item(f"{group}-q{n}", group) for group in ("g1", "g2", "g3") for n in range(4)]


def ids(items):
    return [entry.item_id for entry in items]


def rank(seed, item_id):
    return hashlib.sha256(json.dumps([seed, item_id]).encode()).digest()


def test_groups_keep_only_those_groups():
    assert ids(select(ITEMS, groups=["g3", "g1"])) == [i for i in ids(ITEMS) if i[:2] != "g2"]


@pytest.mark.parametrize("limit", [None, 0, 1])
def test_an_unknown_group_lists_the_known_ones_even_under_a_limit(limit):
    with pytest.raises(SelectionError, match=r"unknown group 'nope'; known groups: g1, g2, g3"):
        list(select(ITEMS, groups=["g1", "nope"], limit=limit))


def test_a_group_of_a_dataset_without_groups_is_unknown():
    with pytest.raises(SelectionError, match="has no groups"):
        list(select([item("a")], groups=["g1"]))


def test_a_sample_is_the_first_ranks_and_does_not_depend_on_file_order():
    expected = set(sorted(ids(ITEMS), key=lambda i: rank(7, i))[:5])

    forward = ids(select(ITEMS, sample=5, seed=7))
    backward = ids(select(reversed(ITEMS), sample=5, seed=7))

    assert set(forward) == set(backward) == expected
    assert forward == [i for i in ids(ITEMS) if i in expected]  # file order
    assert set(ids(select(ITEMS, sample=5, seed=8))) != expected


@pytest.mark.parametrize(("size", "count"), [(0, 0), (99, 12)])
def test_a_sample_size_outside_the_dataset(size, count):
    assert len(list(select(ITEMS, sample=size))) == count


def test_a_sample_holds_at_most_n_items():
    alive = weakref.WeakValueDictionary()
    most = 0

    def stream():
        nonlocal most
        for number in range(200):
            entry = item(f"q{number}")
            alive[number] = entry
            yield entry
            del entry
            most = max(most, len(alive))

    assert len(list(select(stream(), sample=5))) == 5
    assert most <= 6  # the five kept and the one just read


def test_limit_is_applied_last():
    sampled = ids(select(ITEMS, groups=["g2", "g3"], sample=4, seed=1))
    assert ids(select(ITEMS, groups=["g2", "g3"], sample=4, seed=1, limit=2)) == sampled[:2]
    assert ids(select(ITEMS, limit=3)) == ids(ITEMS)[:3]


def test_split_keeps_one_side():
    assert {i[:2] for i in ids(select(ITEMS, split="dev", development=["g2"]))} == {"g2"}
    assert {i[:2] for i in ids(select(ITEMS, split="held-out", development=["g2"]))} == {
        "g1",
        "g3",
    }


def test_the_committed_splits_list_the_development_conversations():
    with (ROOT / "eval" / "protocol" / "splits.toml").open("rb") as file:
        tables = tomllib.load(file)
    assert tables["locomo"]["development"] == ["conv-26", "conv-30", "conv-41"]
    assert tables["longmemeval"]["development"] == []


# --- The command --------------------------------------------------------------


class Recorder:
    """A memory system that records what reaches it."""

    def __init__(self):
        self.ingests = 0
        self.questions = []

    def reset(self):
        pass

    def ingest(self, items):
        self.ingests += 1

    def answer(self, question, as_of=None):
        self.questions.append(question)
        return "answer"


class Judge:
    model_id = "fake-judge"

    def judge(self, question, gold_answer, prediction):
        return Verdict.CORRECT


@pytest.fixture
def system(monkeypatch):
    recorder = Recorder()
    created = []

    def create_system(settings):
        created.append(recorder)
        return recorder

    recorder.created = created
    monkeypatch.setattr(harness, "create_system", create_system)
    monkeypatch.setattr(harness, "create_judge", lambda settings: Judge())
    return recorder


@pytest.fixture
def work(tmp_path, monkeypatch):
    """A working directory with three LoCoMo conversations; ``conv-26`` is development data."""
    monkeypatch.chdir(tmp_path)
    record = json.loads((FIXTURES / "locomo.json").read_text())[0]
    records = [{**record, "sample_id": name} for name in ("conv-26", "conv-99", "conv-30")]
    (tmp_path / "locomo.json").write_text(json.dumps(records))
    (tmp_path / "cfg.toml").write_text('seed = 3\n[embedding]\nprovider = "hashing"\n')
    return tmp_path


def add_splits(work, text=None):
    path = work / "eval" / "protocol" / "splits.toml"
    path.parent.mkdir(parents=True)
    path.write_text(text or (ROOT / "eval" / "protocol" / "splits.toml").read_text())
    return path


def run(*argv, benchmark="locomo", data="locomo.json"):
    return main(
        ["eval", benchmark, "--config", "cfg.toml", "--data", str(data), "--out", "out", *argv]
    )


def rows(work):
    path = work / "out" / "results" / "locomo.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def manifest(work):
    return json.loads((work / "out" / "manifest.json").read_text())


def assert_refused(work, system, capsys, message):
    err = capsys.readouterr().err
    assert message in err
    assert system.created == []
    assert system.ingests == 0
    assert not (work / "out").exists()


@pytest.mark.parametrize(
    "argv",
    [
        (),
        ("--group", "conv-99"),
        ("--split", "held-out"),
        ("--limit", "6"),  # five questions of conv-26, then one of conv-99
        ("--sample", "15"),
        ("--group", "conv-26", "--group", "conv-99", "--limit", "6"),
    ],
)
def test_held_out_questions_need_the_flag(argv, work, system, capsys):
    add_splits(work)

    assert run(*argv) == 2
    assert_refused(work, system, capsys, "--held-out")


@pytest.mark.parametrize(
    ("argv", "count"),
    [
        (("--split", "dev"), 10),
        (("--group", "conv-30"), 5),
        (("--limit", "5"), 5),
        (("--limit", "0"), 0),
    ],
)
def test_development_questions_run_without_the_flag(argv, count, work, system):
    add_splits(work)

    assert run(*argv) == 0
    assert len(rows(work)) == count
    assert manifest(work)["held_out"] is False


def test_the_flag_allows_held_out_questions_and_is_recorded(work, system):
    add_splits(work)

    assert run("--held-out") == 0
    assert len(rows(work)) == 15
    assert system.ingests == 3
    assert manifest(work)["held_out"] is True


def test_held_out_records_what_was_asked_not_the_flag(work, system):
    add_splits(work)

    assert run("--held-out", "--split", "dev") == 0
    assert manifest(work)["held_out"] is False


def test_without_the_splits_file_there_is_no_guard(work, system):
    assert run() == 0
    assert len(rows(work)) == 15
    assert manifest(work)["held_out"] is None


def test_the_manifest_records_the_selection(work, system):
    assert run("--group", "conv-99", "--group", "conv-26", "--sample", "4", "--limit", "3") == 0

    assert manifest(work)["selection"] == {
        "groups": ["conv-26", "conv-99"],
        "sample": 4,
        "seed": 3,  # the settings seed
        "split": None,
        "limit": 3,
    }
    assert len(rows(work)) == 3


def test_seed_replaces_the_settings_seed(work, system):
    assert run("--sample", "4", "--seed", "11") == 0

    everything = [f"{c}-q{n}" for c in ("conv-26", "conv-99", "conv-30") for n in range(5)]
    expected = set(sorted(everything, key=lambda i: rank(11, i))[:4])
    assert {row["item_id"] for row in rows(work)} == expected
    assert manifest(work)["selection"]["seed"] == 11


def test_limit_alone_is_passed_to_the_loader_as_before(work, system, monkeypatch):
    limits = []
    real = harness.load_items

    def load_items(benchmark, path=None, limit=None):
        limits.append(limit)
        return real(benchmark, path, limit)

    monkeypatch.setattr(harness, "load_items", load_items)

    assert run("--limit", "2") == 0
    # Once to identify the questions, once to run them.
    assert limits == [2, 2]
    assert [row["item_id"] for row in rows(work)] == ["conv-26-q0", "conv-26-q1"]
    assert manifest(work)["selection"]["limit"] == 2


def test_an_unknown_group_exits_2_and_lists_the_known_ones(work, system, capsys):
    assert run("--group", "conv-1") == 2
    assert_refused(work, system, capsys, "known groups: conv-26, conv-99, conv-30")


def test_a_negative_sample_exits_2(work, system, capsys):
    assert run("--sample", "-1") == 2
    assert_refused(work, system, capsys, "--sample")


def test_longmemeval_is_held_out_as_a_whole(work, system, capsys):
    add_splits(work)
    data = FIXTURES / "longmemeval.json"

    assert run(benchmark="longmemeval", data=data) == 2
    assert_refused(work, system, capsys, "--held-out")
    assert run("--held-out", benchmark="longmemeval", data=data) == 0
    assert len(system.questions) == 3


def test_other_benchmarks_are_not_guarded_and_have_no_split(work, system, capsys):
    add_splits(work)
    data = ROOT / "eval" / "corpora" / "drift"

    assert run("--split", "dev", benchmark="drift", data=data) == 2
    assert_refused(work, system, capsys, "--split applies to")
    assert run("--limit", "1", benchmark="drift", data=data) == 0
    assert manifest(work)["held_out"] is False


def test_split_needs_the_splits_file(work, system, capsys):
    assert run("--split", "dev") == 2
    assert_refused(work, system, capsys, "splits.toml")


@pytest.mark.parametrize(
    "text",
    ["[locomo", 'locomo = "conv-26"', '[locomo]\ndevelopment = "conv-26"', "#" * 70_000],
)
def test_an_unusable_splits_file_is_not_the_same_as_none(text, work, system, capsys):
    add_splits(work, text)

    assert run() == 2
    assert_refused(work, system, capsys, "splits.toml")


@pytest.mark.parametrize("target", ["elsewhere.toml", "missing.toml"])
def test_a_symlinked_splits_file_is_refused(target, work, system, capsys):
    (work / "elsewhere.toml").write_text('[locomo]\ndevelopment = ["conv-99"]\n')
    path = add_splits(work)
    path.unlink()
    path.symlink_to(work / target)

    assert run() == 2
    assert_refused(work, system, capsys, "not a regular file")


def test_the_guard_path_is_relative_to_the_working_directory():
    assert selection.SPLITS_PATH == Path("eval/protocol/splits.toml")
