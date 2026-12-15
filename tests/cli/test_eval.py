import json
from pathlib import Path

import pytest

from agentmem.cli import main
from agentmem.eval import harness
from agentmem.eval.types import Verdict

FIXTURE = Path(__file__).parent.parent / "fixtures" / "eval_memory" / "longmemeval.json"


class EchoLLM:
    model_id = "echo"

    def complete(self, prompt, *, max_tokens=None):
        return "Porto"


class FakeJudge:
    model_id = "fake-judge"

    def judge(self, question, gold_answer, prediction):
        return Verdict.CORRECT


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(harness, "OpenAICompatibleClient", lambda settings: EchoLLM())
    monkeypatch.setattr(harness, "create_judge", lambda settings: FakeJudge())


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "cfg.toml"
    path.write_text('[embedding]\nprovider = "hashing"\ndim = 64\n')
    return path


def test_unknown_benchmark_exits_2(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["eval", "unknown-bench"])
    assert exit_info.value.code == 2


def test_missing_dataset_exits_1_with_the_download_hint(tmp_path, config, capsys):
    code = main(
        ["eval", "longmemeval", "--config", str(config), "--data", str(tmp_path / "none.json")]
    )
    assert code == 1
    err = capsys.readouterr().err
    assert "no dataset file" in err
    assert "download" in err.lower()


def test_missing_drift_dataset_exits_1_with_a_hint(tmp_path, config, capsys):
    code = main(["eval", "drift", "--config", str(config), "--data", str(tmp_path / "none")])
    assert code == 1
    assert "pass --data" in capsys.readouterr().err


def test_vector_rag_runs_offline(offline, tmp_path, config, capsys):
    out = tmp_path / "out"
    code = main(
        [
            "eval",
            "longmemeval",
            "--config",
            str(config),
            "--data",
            str(FIXTURE),
            "--limit",
            "2",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    lines = (out / "results" / "longmemeval.jsonl").read_text().splitlines()
    assert len(lines) == 2
    summary = json.loads((out / "summary.json").read_text())
    assert summary["system"] == "vector_rag"
    assert summary["errors"] == 0
    assert (out / "manifest.json").is_file()
    assert "2 item(s)" in capsys.readouterr().out
