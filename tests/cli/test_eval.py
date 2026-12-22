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
    captured = capsys.readouterr()
    assert "2 item(s)" in captured.out
    assert "extraction_failed" not in captured.out


def test_endpoint_lines_go_to_stderr_before_the_run(offline, tmp_path, capsys):
    path = tmp_path / "cfg.toml"
    path.write_text(
        '[embedding]\nprovider = "hashing"\ndim = 64\n'
        "[models.extraction]\n"
        'base_url = "http://localhost:9000/v1/x?key=zq-secret"\n'
        'model = "m1"\ntimeout_seconds = 120\nmax_tokens = 4096\n'
        "[models.extraction.extra_body]\nthinking = false\n"
    )
    out = tmp_path / "out"
    code = main(
        ["eval", "longmemeval", "--config", str(path), "--data", str(FIXTURE), "--limit", "1"]
        + ["--out", str(out)]
    )
    assert code == 0
    captured = capsys.readouterr()
    lines = [line for line in captured.err.splitlines() if line.startswith("agentmem: model ")]
    assert [line.split()[2] for line in lines] == [
        "extraction:",
        "gardener:",
        "synthesis:",
        "judge:",
    ]
    assert (
        "localhost:9000 model=m1 timeout=120.0s max_tokens=4096 extra_body_keys=thinking"
        in (lines[0])
    )
    # Not hex, so that it cannot turn up by chance in the manifest's commit or config hashes.
    for secret in ("zq-secret", "/v1/x"):
        assert secret not in captured.err
        assert secret not in (out / "manifest.json").read_text()


def test_final_line_ignores_bool_extraction_failed(offline, tmp_path, config, monkeypatch, capsys):
    real = harness.run_benchmark

    def run(*args, **kwargs):
        result = real(*args, **kwargs)
        result.summary["extraction_failed"] = True
        return result

    monkeypatch.setattr(harness, "run_benchmark", run)
    args = ["eval", "longmemeval", "--config", str(config), "--data", str(FIXTURE)]
    assert main([*args, "--limit", "1", "--out", str(tmp_path / "o")]) == 0
    assert "extraction_failed" not in capsys.readouterr().out


def test_final_line_shows_extraction_failed_only_when_positive(
    offline, tmp_path, config, monkeypatch, capsys
):
    real = harness.run_benchmark

    def run(*args, **kwargs):
        result = real(*args, **kwargs)
        result.summary["extraction_failed"] = 3
        return result

    monkeypatch.setattr(harness, "run_benchmark", run)
    args = ["eval", "longmemeval", "--config", str(config), "--data", str(FIXTURE)]
    assert main([*args, "--limit", "1", "--out", str(tmp_path / "o")]) == 0
    assert "extraction_failed 3" in capsys.readouterr().out
