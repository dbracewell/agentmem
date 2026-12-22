"""Additional verification checks for the comparison protocol and configs (S-041)."""

import re
from pathlib import Path

import pytest

from agentmem.config import load_settings
from agentmem.eval.judging import JudgingError, judge_budget

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "eval" / "protocol" / "PROTOCOL.md"
CONFIGS = [ROOT / "eval" / "protocol" / "configs" / f"{name}.toml" for name in ("small", "large")]


def test_protocol_approval_row_is_empty() -> None:
    lines = PROTOCOL.read_text(encoding="utf-8").splitlines()
    header_index = lines.index("| Approved by | Date | Commit |")
    assert lines[header_index + 1] == "|---|---|---|"
    cells = [cell.strip() for cell in lines[header_index + 2].strip().strip("|").split("|")]
    assert cells == ["", "", ""]


def test_protocol_requires_checking_openai_rules_before_judge_trial() -> None:
    text = " ".join(PROTOCOL.read_text(encoding="utf-8").split())
    assert re.search(
        r"OpenAI request rules are unverified.*Before the judge trial, check the current OpenAI",
        text,
    )


@pytest.mark.parametrize("path", CONFIGS, ids=lambda path: path.stem)
def test_config_ships_without_judge_token_limit_and_refuses_remote_judge(path: Path) -> None:
    settings = load_settings(path, env={})
    assert settings.eval.judge_token_limit is None
    with pytest.raises(JudgingError, match="judge_token_limit"):
        judge_budget(settings)


def test_protocol_config_judge_fields_marked_unverified() -> None:
    for path in CONFIGS:
        text = path.read_text(encoding="utf-8")
        assert 'max_tokens_field = "max_completion_tokens"' in text
        assert "send_temperature = false" in text
        assert "UNVERIFIED" in text
