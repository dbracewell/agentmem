"""Tester verification for S-077: ablation flags apply to `agentmem eval` and its manifest."""

import json
from pathlib import Path

import pytest

from agentmem.cli import main
from agentmem.config import TieringMode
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


class _StubSystem:
    def reset(self) -> None:
        pass

    def ingest(self, items) -> None:
        pass

    def answer(self, question, as_of=None) -> str:
        return "Porto"


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(harness, "OpenAICompatibleClient", lambda settings: _EchoLLM())
    monkeypatch.setattr(harness, "create_judge", lambda settings: _FakeJudge())
    monkeypatch.delenv("AGENTMEM_ABLATION__TIERING_MODE", raising=False)
    monkeypatch.delenv("AGENTMEM_ABLATION__OVERWRITE_ONLY", raising=False)
    monkeypatch.delenv("AGENTMEM_ABLATION__DISABLE_GARDENER", raising=False)


def _manifest(out: Path) -> dict:
    return json.loads((out / "manifest.json").read_text())


def test_tiering_mode_all_small_overrides_toml_and_reaches_create_system(
    offline, monkeypatch, tmp_path
):
    cfg = tmp_path / "cfg.toml"
    cfg.write_text(
        '[embedding]\nprovider = "hashing"\ndim = 64\n\n[ablation]\ntiering_mode = "tiered"\n'
    )
    seen: list[TieringMode] = []
    real_create = harness.create_system

    def record_create(settings):
        seen.append(settings.ablation.tiering_mode)
        return real_create(settings)

    monkeypatch.setattr(harness, "create_system", record_create)
    out = tmp_path / "out"
    code = main(
        [
            "--tiering-mode",
            "all-small",
            "eval",
            "longmemeval",
            "--config",
            str(cfg),
            "--data",
            str(FIXTURE),
            "--limit",
            "1",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    assert seen == [TieringMode.ALL_SMALL]
    assert _manifest(out)["flags"]["tiering_mode"] == "all-small"


def test_tiering_mode_all_small_overrides_env_var(offline, monkeypatch, tmp_path):
    cfg = tmp_path / "cfg.toml"
    cfg.write_text('[embedding]\nprovider = "hashing"\ndim = 64\n')
    monkeypatch.setenv("AGENTMEM_ABLATION__TIERING_MODE", "tiered")
    seen: list[TieringMode] = []
    monkeypatch.setattr(
        harness,
        "create_system",
        lambda settings: seen.append(settings.ablation.tiering_mode) or _StubSystem(),
    )
    out = tmp_path / "out"
    code = main(
        [
            "--config",
            str(cfg),
            "--tiering-mode",
            "all-small",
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
    assert code == 0
    assert seen == [TieringMode.ALL_SMALL]
    assert _manifest(out)["flags"]["tiering_mode"] == "all-small"


def test_agentmem_system_eval_uses_tiering_mode_all_small_without_frontier(
    offline, monkeypatch, tmp_path, capsys
):
    from agentmem.llm import routing
    from agentmem.llm.fake import ScriptedLLM

    cfg = tmp_path / "cfg.toml"
    cfg.write_text(
        '[embedding]\nprovider = "hashing"\ndim = 64\n\n'
        '[eval]\nsystem = "agentmem"\n\n'
        '[ablation]\ntiering_mode = "tiered"\n'
    )
    llm = ScriptedLLM({"claims": []}, model_id="small-test")
    monkeypatch.setattr(routing, "OpenAICompatibleClient", lambda model, **_: llm)

    # Without the flag, tiered mode from the file demands a frontier model and fails.
    out_fail = tmp_path / "out_fail"
    assert (
        main(
            [
                "eval",
                "longmemeval",
                "--config",
                str(cfg),
                "--data",
                str(FIXTURE),
                "--limit",
                "1",
                "--out",
                str(out_fail),
            ]
        )
        == 1
    )
    assert "large model" in capsys.readouterr().err

    # With --tiering-mode all-small, no frontier model is needed and the manifest records it.
    out_ok = tmp_path / "out_ok"
    code = main(
        [
            "--tiering-mode",
            "all-small",
            "eval",
            "longmemeval",
            "--config",
            str(cfg),
            "--data",
            str(FIXTURE),
            "--limit",
            "1",
            "--out",
            str(out_ok),
        ]
    )
    assert code == 0
    assert _manifest(out_ok)["flags"]["tiering_mode"] == "all-small"


def test_single_ablation_flag_keeps_other_toml_flags(offline, tmp_path):
    cfg = tmp_path / "cfg.toml"
    cfg.write_text(
        '[embedding]\nprovider = "hashing"\ndim = 64\n\n'
        "[ablation]\noverwrite_only = true\ndisable_gardener = true\n"
    )
    out = tmp_path / "out"
    code = main(
        [
            "--tiering-mode",
            "all-small",
            "eval",
            "longmemeval",
            "--config",
            str(cfg),
            "--data",
            str(FIXTURE),
            "--limit",
            "1",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    flags = _manifest(out)["flags"]
    assert flags == {
        "disable_gardener": True,
        "overwrite_only": True,
        "tiering_mode": "all-small",
        "source_fallback": "auto",
    }


def test_eval_without_flags_uses_default_ablation_values(offline, tmp_path):
    cfg = tmp_path / "cfg.toml"
    cfg.write_text('[embedding]\nprovider = "hashing"\ndim = 64\n')
    out = tmp_path / "out"
    code = main(
        [
            "eval",
            "longmemeval",
            "--config",
            str(cfg),
            "--data",
            str(FIXTURE),
            "--limit",
            "1",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    flags = _manifest(out)["flags"]
    assert flags == {
        "disable_gardener": False,
        "overwrite_only": False,
        "tiering_mode": "all-small",
        "source_fallback": "auto",
    }
