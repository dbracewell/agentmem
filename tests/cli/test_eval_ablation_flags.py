"""Global ablation flags apply to `agentmem eval` and show in its manifest (S-077)."""

import json
from pathlib import Path

import pytest

from agentmem.cli import main
from agentmem.eval import harness
from agentmem.eval.types import Verdict

FIXTURE = Path(__file__).parent.parent / "fixtures" / "eval_memory" / "longmemeval.json"


class _EchoLLM:
    model_id = "echo"

    def complete(self, prompt, *, max_tokens=None):
        return "Porto"


class _FakeJudge:
    model_id = "fake-judge"

    def judge(self, question, gold_answer, prediction):
        return Verdict.CORRECT


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(harness, "OpenAICompatibleClient", lambda settings: _EchoLLM())
    monkeypatch.setattr(harness, "create_judge", lambda settings: _FakeJudge())


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "cfg.toml"
    path.write_text('[embedding]\nprovider = "hashing"\ndim = 64\n')
    return path


def _manifest(out: Path) -> dict:
    return json.loads((out / "manifest.json").read_text())


def _eval(config: Path, out: Path, *flags: str) -> int:
    return main(
        [
            "--config",
            str(config),
            *flags,
            "eval",
            "longmemeval",
            "--data",
            str(FIXTURE),
            "--limit",
            "1",
            "--out",
            str(out),
        ]
    )


def test_tiering_mode_flag_reaches_the_eval_manifest(offline, config, tmp_path):
    out = tmp_path / "out"
    assert _eval(config, out, "--tiering-mode", "all-small") == 0
    assert _manifest(out)["flags"]["tiering_mode"] == "all-small"


def test_all_global_flags_reach_the_eval_manifest(offline, config, tmp_path):
    out = tmp_path / "out"
    code = _eval(
        config, out, "--disable-gardener", "--overwrite-only", "--tiering-mode", "frontier-only"
    )
    assert code == 0
    flags = _manifest(out)["flags"]
    assert flags["disable_gardener"] is True
    assert flags["overwrite_only"] is True
    assert flags["tiering_mode"] == "frontier-only"


def test_without_flags_the_manifest_keeps_the_file_values(offline, tmp_path):
    config = tmp_path / "cfg.toml"
    config.write_text(
        '[embedding]\nprovider = "hashing"\ndim = 64\n\n[ablation]\ntiering_mode = "tiered"\n'
    )
    out = tmp_path / "out"
    assert _eval(config, out) == 0
    flags = _manifest(out)["flags"]
    assert flags["tiering_mode"] == "tiered"
    assert flags["overwrite_only"] is False
    assert flags["disable_gardener"] is False
