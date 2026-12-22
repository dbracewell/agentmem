"""The cumulative token limit of a remote judge (S-038, ADR-0017 §4)."""

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from agentmem.cli import main
from agentmem.config import load_settings
from agentmem.eval import harness
from agentmem.eval.judge import LLMJudge, judge_prompt
from agentmem.eval.types import BenchInput, BenchItem
from agentmem.llm.openai_compat import OpenAICompatibleClient
from agentmem.models import QueryType

LEDGER = Path("eval/runs/judge-ledger.jsonl")
BASE = '[embedding]\nprovider = "hashing"\n'
REMOTE = BASE + '[models.judge]\nbase_url = "https://judge.example/v1"\nmax_tokens = 100\n'


class System:
    def reset(self) -> None:
        pass

    def ingest(self, items) -> None:
        pass

    def answer(self, question, as_of=None) -> str:
        return "the prediction"


class Server:
    """The judge endpoint: counts requests; ``usage`` is reported unless ``None``."""

    def __init__(self) -> None:
        self.requests = 0
        self.usage: dict | None = {"prompt_tokens": 40, "completion_tokens": 10}
        self.quota_after: int | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests += 1
        if self.quota_after is not None and self.requests > self.quota_after:
            return httpx.Response(429, json={"error": {"code": "insufficient_quota"}})
        body = {
            "model": "judge-1",
            "choices": [{"message": {"content": '{"correct": true}'}, "finish_reason": "stop"}],
        }
        if self.usage is not None:
            body["usage"] = self.usage
        return httpx.Response(200, json=body)


def item(n: int) -> BenchItem:
    return BenchItem(
        item_id=f"q{n}",
        inputs=(BenchInput(text=f"fact {n}", at=datetime(2025, 1, 1, tzinfo=UTC)),),
        question=f"question {n}",
        gold_answer="gold",
        query_type=QueryType.FACTUAL,
    )


@pytest.fixture
def server(tmp_path, monkeypatch) -> Server:
    monkeypatch.chdir(tmp_path)
    fake = Server()
    monkeypatch.setitem(
        harness.BENCHMARKS, "locomo", lambda path, limit: iter([item(n) for n in range(4)][:limit])
    )
    monkeypatch.setattr(harness, "create_system", lambda settings: System())
    monkeypatch.setattr(
        harness,
        "create_judge",
        lambda settings: LLMJudge(
            OpenAICompatibleClient(settings.models.judge, transport=httpx.MockTransport(fake))
        ),
    )
    return fake


def config(limit: int | None = 1_000_000, text: str = REMOTE) -> None:
    if limit is not None:
        text += f"[eval]\njudge_token_limit = {limit}\n"
    Path("cfg.toml").write_text(text)


def run(out: str = "out", *extra: str) -> int:
    return main(["eval", "locomo", "--config", "cfg.toml", "--out", out, *extra])


def grade(*argv: str) -> int:
    return main(["eval-judge", "--config", "cfg.toml", *argv])


def lines(out: str = "out") -> list[dict]:
    text = (Path(out) / "results" / "locomo.jsonl").read_text()
    return [json.loads(line) for line in text.splitlines()]


def verdicts(out: str = "out") -> list:
    return [line["verdict"] for line in lines(out)]


def manifest(out: str = "out") -> dict:
    return json.loads((Path(out) / "manifest.json").read_text())


def ledger() -> list[dict]:
    return [json.loads(line) for line in LEDGER.read_text().splitlines()]


def test_remote_judge_without_a_limit_makes_no_request(server, capsys):
    config(limit=None)

    assert run() == 1

    assert server.requests == 0
    assert not Path("out").exists()
    assert "eval.judge_token_limit" in capsys.readouterr().err


def test_eval_judge_without_a_limit_changes_nothing(server, capsys):
    config(limit=None)
    assert run("out", "--no-judge") == 0
    before = manifest()

    assert grade("out", "--rejudge") == 1

    assert server.requests == 0
    assert manifest() == before
    assert "eval.judge_token_limit" in capsys.readouterr().err


def test_loopback_judge_needs_no_limit_and_writes_no_ledger(server):
    config(limit=None, text=BASE)

    assert run() == 0

    assert server.requests == 4
    assert not LEDGER.exists()


def test_every_call_is_entered_without_content_and_adds_up_across_runs(server):
    config()

    assert run("a") == 0
    assert run("b") == 0

    entries = ledger()
    assert len(entries) == 8
    assert set(entries[0]) == {"time", "run", "item", "model", "tokens"}
    assert [entry["tokens"] for entry in entries] == [50] * 8
    assert (entries[0]["run"], entries[0]["item"], entries[0]["model"]) == ("a", "q0", "judge-1")
    text = LEDGER.read_text()
    for secret in ("question", "gold", "prediction"):
        assert secret not in text


def test_a_call_without_usage_is_charged_an_estimate(server):
    config()
    server.usage = None

    assert run("out", "--limit", "1") == 0

    prompt = judge_prompt("question 0", "gold", "the prediction")
    assert [entry["tokens"] for entry in ledger()] == [math.ceil(len(prompt) / 3) + 100]


def test_the_limit_stops_judging_and_eval_judge_finishes_the_run(server, capsys):
    config(limit=100)

    assert run() == 1

    assert server.requests == 2
    assert verdicts() == ["correct", "correct", None, None]
    assert [line["prediction"] for line in lines()] == ["the prediction"] * 4
    assert manifest()["status"] == "incomplete"
    assert "eval-judge out" in capsys.readouterr().err

    assert grade("out") == 1  # the total survives the restart
    assert server.requests == 2
    assert manifest()["status"] == "incomplete"

    config(limit=1000)
    assert grade("out") == 0
    assert verdicts() == ["correct"] * 4
    assert manifest()["status"] == "complete"
    assert "status_before_judging_stopped" not in manifest()


def test_eval_judge_marks_a_complete_run_incomplete_at_the_limit(server, capsys):
    config(limit=50)
    assert run("a", "--no-judge") == 0
    assert run("b", "--no-judge") == 0

    assert grade("a", "b") == 1

    assert server.requests == 1
    assert [manifest(out)["status"] for out in ("a", "b")] == ["incomplete"] * 2
    captured = capsys.readouterr()
    assert "graded 1 answer(s)" in captured.out
    assert "judge_token_limit" in captured.err


def test_rejudge_at_the_limit_keeps_the_old_verdicts(server, capsys):
    config()
    assert run() == 0
    config(limit=1)

    assert grade("out", "--rejudge") == 1

    assert verdicts() == ["correct"] * 4
    assert manifest()["status"] == "complete"
    assert "nothing was changed" in capsys.readouterr().err


def test_a_used_up_quota_stops_judging(server, capsys):
    config()
    server.quota_after = 1

    assert run() == 1

    assert server.requests == 2
    assert verdicts() == ["correct", None, None, None]
    assert lines()[1]["judge_error"] is None
    assert manifest()["status"] == "incomplete"
    assert len(ledger()) == 2
    assert "quota" in capsys.readouterr().err


@pytest.mark.parametrize(
    "content",
    [
        b"not json\n",
        b'{"tokens": 1}',  # cut off: no newline
        b'{"tokens": -5}\n',
        b'{"tokens": "5"}\n',
        b'{"time": "x"}\n',
        b"[]\n",
        b"\n",
        b"\xff\n",
    ],
)
def test_a_damaged_ledger_stops_remote_judging(server, capsys, content):
    config()
    LEDGER.parent.mkdir(parents=True)
    LEDGER.write_bytes(content)

    assert run() == 1

    assert server.requests == 0
    assert LEDGER.read_bytes() == content
    assert "judge ledger" in capsys.readouterr().err


@pytest.mark.parametrize("target", ["elsewhere", "missing"])
def test_a_linked_ledger_is_refused(server, target):
    config()
    Path("elsewhere").write_text("")
    LEDGER.parent.mkdir(parents=True)
    LEDGER.symlink_to(Path(target).resolve())

    assert run() == 1

    assert server.requests == 0
    assert Path("elsewhere").read_text() == ""


def test_the_limit_does_not_block_resume(server):
    config(limit=100)
    assert run() == 1
    first = load_settings("cfg.toml", env={}).answer_config_hash()
    config(limit=5000)

    assert load_settings("cfg.toml", env={}).answer_config_hash() == first
    assert run("out", "--resume") == 0
    assert manifest()["status"] == "complete"
