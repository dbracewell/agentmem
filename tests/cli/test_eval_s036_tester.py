"""Extra checks for `agentmem eval` (S-036): exit codes, hints, defaults and per-item failures."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from agentmem.cli import main
from agentmem.config import load_settings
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


@pytest.mark.parametrize("benchmark", ["longmemeval", "locomo", "graphrag-bench", "drift"])
def test_a_missing_dataset_exits_one_with_a_download_hint(benchmark, tmp_path, config, capsys):
    code = main(["eval", benchmark, "--config", str(config), "--data", str(tmp_path / "absent")])

    assert code == 1
    err = capsys.readouterr().err
    assert "agentmem: error:" in err
    assert "download" in err.lower() or "--data" in err


@pytest.mark.parametrize("limit", ["-1", "-5"])
def test_a_negative_limit_is_a_usage_error(limit, config, capsys):
    assert main(["eval", "longmemeval", "--config", str(config), "--limit", limit]) == 2
    assert "--limit" in capsys.readouterr().err


def test_the_agentmem_system_is_not_available_yet(config, capsys):
    config.write_text('[embedding]\nprovider = "hashing"\n[eval]\nsystem = "agentmem"\n')
    code = main(
        ["eval", "longmemeval", "--config", str(config), "--data", str(FIXTURE), "--limit", "1"]
    )
    assert code == 1
    assert "not available yet" in capsys.readouterr().err


def test_item_failures_are_reported_and_the_command_still_succeeds(
    offline, monkeypatch, tmp_path, config, capsys
):
    class HalfBroken:
        def reset(self) -> None:
            pass

        def ingest(self, items) -> None:
            pass

        def answer(self, question, as_of=None) -> str:
            raise RuntimeError("no chunks")

    monkeypatch.setattr(harness, "create_system", lambda settings: HalfBroken())
    out = tmp_path / "out"
    code = main(
        [
            "eval",
            "longmemeval",
            "--config",
            str(config),
            "--data",
            str(FIXTURE),
            "--out",
            str(out),
        ]
    )

    assert code == 0
    rows = [
        json.loads(line)
        for line in (out / "results" / "longmemeval.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 3
    assert all(row["error"] == "RuntimeError: no chunks" for row in rows)
    summary = json.loads((out / "summary.json").read_text())
    assert (summary["items"], summary["answered"], summary["errors"]) == (3, 0, 3)
    assert "3 failed" in capsys.readouterr().out


def test_the_default_output_directory_is_eval_runs_benchmark(
    offline, tmp_path, config, monkeypatch, capsys
):
    workdir = tmp_path / "work"
    workdir.mkdir()
    monkeypatch.chdir(workdir)

    code = main(["eval", "longmemeval", "--config", str(config), "--data", str(FIXTURE)])
    assert code == 0
    out = workdir / "eval" / "runs" / "longmemeval"
    assert [row["item_id"] for row in _rows(out)] == ["ku1", "tr1", "ms1_abs"]
    assert (out / "summary.json").is_file()
    assert (out / "manifest.json").is_file()
    assert "eval/runs/longmemeval" in capsys.readouterr().out


def _rows(out: Path) -> list[dict]:
    path = out / "results" / "longmemeval.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def _run(out: Path, *argv: str) -> int:
    return main(["eval", "longmemeval", "--data", str(FIXTURE), "--out", str(out), *argv])


def test_the_manifest_records_the_configuration_the_run_used(offline, tmp_path):
    config = tmp_path / "cfg.toml"
    config.write_text(
        'seed = 17\n\n[embedding]\nprovider = "hashing"\ndim = 64\n'
        "\n[ablation]\ndisable_gardener = true\n"
    )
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
            "1",
            "--out",
            str(out),
        ]
    )
    assert code == 0

    manifest = json.loads((out / "manifest.json").read_text())
    settings = load_settings(config)
    assert manifest["config_hash"] == settings.config_hash()
    assert manifest["seed"] == 17
    assert manifest["flags"]["disable_gardener"] is True
    assert manifest["model_ids"]["task:judge"] == "fake-judge"
    assert manifest["model_ids"]["embedding"].startswith("hashing:")
    assert manifest["git_sha"]


def test_the_vector_rag_baseline_answers_from_the_fixture_chunks(monkeypatch, tmp_path, config):
    prompts: list[str] = []

    class RecordingLLM:
        model_id = "record"

        def complete(self, prompt, *, max_tokens=None):
            prompts.append(prompt)
            return "Porto"

    monkeypatch.setattr(harness, "OpenAICompatibleClient", lambda settings: RecordingLLM())
    monkeypatch.setattr(harness, "create_judge", lambda settings: FakeJudge())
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
            "1",
            "--out",
            str(out),
        ]
    )
    assert code == 0

    assert len(prompts) == 1
    assert "Where does the user live?" in prompts[0]
    assert "I moved to Porto." in prompts[0]
    row = _rows(out)[0]
    assert (row["item_id"], row["prediction"], row["verdict"]) == (
        "ku1",
        "Porto",
        "correct",
    )


def test_the_global_config_option_selects_the_config_too(offline, tmp_path, config, monkeypatch):
    workdir = tmp_path / "work"
    workdir.mkdir()
    monkeypatch.chdir(workdir)

    code = main(
        ["--config", str(config), "eval", "longmemeval", "--data", str(FIXTURE), "--limit", "1"]
    )
    assert code == 0
    out = workdir / "eval" / "runs" / "longmemeval"
    assert [row["item_id"] for row in _rows(out)] == ["ku1"]


def test_a_limit_larger_than_the_dataset_runs_every_item(offline, tmp_path, config, capsys):
    out = tmp_path / "out"
    assert _run(out, "--config", str(config), "--limit", "99") == 0

    assert [row["item_id"] for row in _rows(out)] == ["ku1", "tr1", "ms1_abs"]
    assert json.loads((out / "summary.json").read_text())["items"] == 3
    assert "3 item(s)" in capsys.readouterr().out


def test_limit_zero_writes_the_run_files_without_running_an_item(offline, tmp_path, config, capsys):
    out = tmp_path / "out"
    assert _run(out, "--config", str(config), "--limit", "0") == 0

    assert _rows(out) == []
    summary = json.loads((out / "summary.json").read_text())
    assert (summary["items"], summary["answered"], summary["errors"]) == (0, 0, 0)
    assert json.loads((out / "manifest.json").read_text())["limit"] == 0
    assert "0 item(s), 0 failed" in capsys.readouterr().out


@pytest.mark.integration
def test_the_entry_point_exits_two_for_an_unknown_benchmark(project):
    candidate = Path(sys.executable).with_name("agentmem")
    agentmem_bin = str(candidate) if candidate.is_file() else shutil.which("agentmem")
    assert agentmem_bin is not None
    env = {k: v for k, v in os.environ.items() if not k.startswith("AGENTMEM_")}

    unknown = subprocess.run(
        [agentmem_bin, "eval", "unknown-bench"],
        cwd=project,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert unknown.returncode == 2
    assert "invalid choice" in unknown.stderr

    missing = subprocess.run(
        [agentmem_bin, "eval", "longmemeval", "--config", "agentmem.toml", "--data", "absent.json"],
        cwd=project,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing.returncode == 1
    assert "no dataset file" in missing.stderr
    assert "download" in missing.stderr.lower()


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A working directory with a config that needs no model."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "agentmem.toml").write_text('[embedding]\nprovider = "hashing"\n')
    return tmp_path
