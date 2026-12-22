"""A failing close() in `agentmem eval` logs only class names and keeps the exit code (S-026)."""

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


class BrokenJudge:
    model_id = "fake-judge"

    def __init__(self, closed):
        self.closed = closed

    def judge(self, question, gold_answer, prediction):
        return Verdict.CORRECT

    def close(self):
        self.closed.append("judge")
        raise RuntimeError("secret-key")


@pytest.mark.parametrize(("run_fails", "expected_code"), [(False, 0), (True, 1)])
def test_close_failures_log_only_class_names(
    tmp_path, monkeypatch, capsys, run_fails, expected_code
):
    closed: list[str] = []
    real_create_system = harness.create_system

    def create_system(settings):
        system = real_create_system(settings)

        def close():
            closed.append("system")
            raise RuntimeError("secret-key")

        system.close = close
        return system

    monkeypatch.setattr(harness, "OpenAICompatibleClient", lambda settings: EchoLLM())
    monkeypatch.setattr(harness, "create_system", create_system)
    monkeypatch.setattr(harness, "create_judge", lambda settings: BrokenJudge(closed))
    if run_fails:

        def run_benchmark(*args, **kwargs):
            raise harness.EvalError("run broke")

        monkeypatch.setattr(harness, "run_benchmark", run_benchmark)
    config = tmp_path / "cfg.toml"
    config.write_text('[embedding]\nprovider = "hashing"\ndim = 64\n')

    code = main(
        ["eval", "longmemeval", "--config", str(config), "--data", str(FIXTURE)]
        + ["--limit", "1", "--out", str(tmp_path / "out")]
    )

    assert code == expected_code
    assert closed == ["system", "judge"]
    err = capsys.readouterr().err
    assert "closing VectorRAG failed: RuntimeError" in err
    assert "closing BrokenJudge failed: RuntimeError" in err
    assert "secret-key" not in err
    assert "Traceback" not in err
