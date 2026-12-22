import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from agentmem.cli import main
from agentmem.config import ModelSettings
from agentmem.eval import harness
from agentmem.eval.judge import LLMJudge
from agentmem.eval.types import BenchInput, BenchItem, Verdict
from agentmem.llm.base import LLMError
from agentmem.llm.openai_compat import OpenAICompatibleClient
from agentmem.models import QueryType


class System:
    def reset(self) -> None:
        pass

    def ingest(self, items) -> None:
        pass

    def answer(self, question, as_of=None) -> str:
        return "gold"


class Judge:
    """Counts its calls; fails on the questions in ``fail``."""

    model_id = "fake-judge"

    def __init__(self) -> None:
        self.asked: list[str] = []
        self.fail: set[str] = set()
        self.created = 0

    def judge(self, question, gold_answer, prediction) -> Verdict:
        self.asked.append(question)
        if question in self.fail:
            raise LLMError("judge down")
        return Verdict.CORRECT


def item(n: int) -> BenchItem:
    return BenchItem(
        item_id=f"q{n}",
        inputs=(BenchInput(text=f"fact {n}", at=datetime(2025, 1, 1, tzinfo=UTC)),),
        question=f"question {n}",
        gold_answer="gold",
        query_type=QueryType.FACTUAL,
    )


@pytest.fixture
def judge(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("cfg.toml").write_text('[embedding]\nprovider = "hashing"\n')
    Path("other.toml").write_text(
        '[embedding]\nprovider = "hashing"\n[models.judge]\nmodel = "other"\n'
    )
    fake = Judge()

    def create_judge(settings):
        fake.created += 1
        return fake

    monkeypatch.setitem(
        harness.BENCHMARKS, "locomo", lambda path, limit: iter([item(n) for n in range(4)][:limit])
    )
    monkeypatch.setattr(harness, "create_system", lambda settings: System())
    monkeypatch.setattr(harness, "create_judge", create_judge)
    return fake


def answer(out: str = "out", *extra: str) -> int:
    return main(["eval", "locomo", "--config", "cfg.toml", "--out", out, *extra])


def grade(*argv: str, config: str = "cfg.toml") -> int:
    return main(["eval-judge", "--config", config, *argv])


def lines(out: str = "out") -> list[dict]:
    text = (Path(out) / "results" / "locomo.jsonl").read_text()
    return [json.loads(line) for line in text.split("\n")[:-1]]


def read(name: str, out: str = "out") -> dict:
    return json.loads((Path(out) / name).read_text())


def verdicts(out: str = "out") -> list:
    return [line["verdict"] for line in lines(out)]


def snapshot() -> dict[str, bytes]:
    return {str(p): p.read_bytes() for p in sorted(Path("out").rglob("*")) if p.is_file()}


def test_eval_judges_by_default_and_names_the_judge(judge):
    assert answer() == 0

    assert verdicts() == ["correct"] * 4
    assert [line["judge_model"] for line in lines()] == ["fake-judge"] * 4
    identity = read("manifest.json")["judge"]
    assert set(identity) == {"host", "model", "request", "extra_body_sha256", "prompt_sha256"}
    assert identity["host"] == "localhost:8080"


def test_no_judge_creates_no_judge(judge, capsys):
    assert answer("out", "--no-judge") == 0

    assert (judge.created, judge.asked) == (0, [])
    assert verdicts() == [None] * 4
    assert read("manifest.json")["judge"] is None
    assert read("summary.json")["unjudged"] == 4
    captured = capsys.readouterr()
    assert "model judge" not in captured.err
    assert "not judged" in captured.out


def test_a_judge_failure_keeps_the_answer_and_is_counted(judge, capsys):
    judge.fail = {"question 1"}

    assert answer() == 0

    line = lines()[1]
    assert line["judge_error"] == "LLMError: judge down"
    assert (line["error"], line["verdict"], line["prediction"]) == (None, None, "gold")
    assert (line["token_f1"], line["exact_match"]) == (1.0, True)
    assert line["latency_seconds"] >= 0
    summary = read("summary.json")
    assert (summary["judge_errors"], summary["errors"]) == (1, 0)
    assert (summary["judge_judged"], summary["judge_accuracy"]) == (3, 1.0)
    assert "judge_errors 1" in capsys.readouterr().out


def test_eval_judge_grades_only_answers_without_a_verdict(judge, capsys):
    judge.fail = {"question 1"}
    assert answer() == 0
    judge.fail, judge.asked = set(), []

    assert grade("out") == 0

    assert judge.asked == ["question 1"]
    assert verdicts() == ["correct"] * 4
    assert lines()[1]["judge_error"] is None
    summary = read("summary.json")
    assert (summary["judge_judged"], summary["judge_errors"], summary["unjudged"]) == (4, 0, 0)
    assert "graded 1 answer(s), judge_errors 0" in capsys.readouterr().out


def test_sample_is_a_seeded_total_across_runs(judge):
    for out in ("a", "b"):
        assert answer(out, "--no-judge") == 0

    def graded() -> list[tuple[str, int]]:
        return [(o, i) for o in ("a", "b") for i, v in enumerate(verdicts(o)) if v is not None]

    assert grade("a", "b", "--sample", "3", "--seed", "7") == 0
    first = graded()
    assert len(first) == len(judge.asked) == 3
    assert grade("a", "b", "--sample", "3", "--seed", "7", "--rejudge") == 0
    assert graded() == first
    assert grade("a", "b", "--sample", "99", "--seed", "7") == 0
    assert len(graded()) == 8


def test_another_judge_is_refused_until_rejudge(judge, capsys):
    assert answer() == 0
    before = snapshot()
    judge.asked, judge.created = [], 0

    assert grade("out", config="other.toml") == 2

    assert "--rejudge" in capsys.readouterr().err
    assert snapshot() == before
    assert (judge.created, judge.asked) == (0, [])

    assert grade("out", "--rejudge", "--sample", "1", config="other.toml") == 0
    assert sorted(verdicts(), key=str) == [None, None, None, "correct"]
    manifest = read("manifest.json")
    assert manifest["judge"]["model"] == "other"
    assert manifest["model_ids"]["judge"] == "other"
    assert read("summary.json")["judge_judged"] == 1


@pytest.mark.parametrize("extra", [[], ["--no-judge"]])
def test_resume_does_not_mix_judges(judge, capsys, monkeypatch, extra):
    class Stops(System):
        def answer(self, question, as_of=None) -> str:
            if question == "question 2":
                raise KeyboardInterrupt
            return "gold"

    monkeypatch.setattr(harness, "create_system", lambda settings: Stops())
    with pytest.raises(KeyboardInterrupt):
        answer()
    identity = read("manifest.json")["judge"]
    monkeypatch.setattr(harness, "create_system", lambda settings: System())
    judge.asked, judge.created = [], 0

    command = ["eval", "locomo", "--config", "other.toml", "--out", "out", "--resume", *extra]
    assert main(command) == 0

    assert (judge.created, judge.asked) == (0, [])
    assert verdicts() == ["correct", "correct", None, None]
    assert read("manifest.json")["judge"] == identity
    assert ("another judge" in capsys.readouterr().err) is not bool(extra)


@pytest.mark.parametrize("damage", ["missing", "no-manifest", "bad-line", "symlink"])
def test_an_unreadable_run_exits_1_and_nothing_is_judged(judge, capsys, damage):
    assert answer("out", "--no-judge") == 0
    if damage != "missing":
        assert answer("broken", "--no-judge") == 0
    results = Path("broken/results/locomo.jsonl")
    if damage == "no-manifest":
        Path("broken/manifest.json").unlink()
    elif damage == "bad-line":
        results.write_text("SECRET not json\n")
    elif damage == "symlink":
        results.rename("elsewhere")
        results.symlink_to(Path("elsewhere").resolve())

    assert grade("out", "broken") == 1

    err = capsys.readouterr().err
    assert "broken" in err and "SECRET" not in err
    assert judge.created == 0
    assert verdicts() == [None] * 4


def test_usage_errors(judge, capsys):
    assert answer("out", "--no-judge") == 0
    assert grade("out", "--sample", "0") == 2
    assert grade("out", "out") == 2


def test_the_request_holds_only_the_question_and_the_two_answers(judge, monkeypatch, capsys):
    bodies: list[dict] = []

    def reply(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "model": "judge-2026",
                "choices": [{"message": {"content": '{"correct": true}'}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 5},
            },
        )

    monkeypatch.setattr(
        harness,
        "create_judge",
        lambda settings: LLMJudge(
            OpenAICompatibleClient(ModelSettings(), transport=httpx.MockTransport(reply))
        ),
    )
    assert answer("out", "--no-judge") == 0

    assert grade("out", "--sample", "2") == 0

    assert len(bodies) == 2
    for body in bodies:
        assert set(body) == {"model", "messages", "max_tokens", "temperature", "response_format"}
        (message,) = body["messages"]
        sent = [t for t in message["content"].split("\n") if t.startswith('{"question"')]
        data = json.loads(sent[0])
        assert set(data) == {"question", "reference_answer", "answer"}
        assert (data["reference_answer"], data["answer"]) == ("gold", "gold")
        text = json.dumps(body)
        assert not any(
            word in text for word in ("locomo", "vector_rag", "item_id", "fact 0", "fact 1")
        )
    graded = [line for line in lines() if line["verdict"] is not None]
    assert [line["judge_model"] for line in graded] == ["judge-2026"] * 2
    assert graded[0]["judge_usage"]["prompt_tokens"] == 100
    assert (
        "tokens used: 210 (prompt 200, completion 10); average per answer 105.0"
        in capsys.readouterr().out
    )
