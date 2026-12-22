"""The comparison protocol, its run configs and the commands the documents give (S-041)."""

import re
import shlex
import tomllib
from pathlib import Path

import pytest

from agentmem.cli import build_parser
from agentmem.config import Settings, load_settings
from agentmem.eval.judging import judge_identity

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "eval" / "protocol" / "PROTOCOL.md"
USAGE = ROOT / "docs" / "usage.md"
CONFIGS = [ROOT / "eval" / "protocol" / "configs" / f"{name}.toml" for name in ("small", "large")]

_FENCE = re.compile(r"^```(\w*)\n(.*?)^```", re.MULTILINE | re.DOTALL)
_SPAN = re.compile(r"`([^`]+)`")


def _load(path: Path) -> Settings:
    return load_settings(path, env={})


@pytest.mark.parametrize("path", CONFIGS, ids=lambda path: path.stem)
def test_config_sets_the_equal_settings(path: Path) -> None:
    settings = _load(path)

    assert settings.eval.top_k == 10
    assert settings.query.context_max_chars == 12000
    assert settings.query.passage_max_chars == 1500
    assert settings.query.fallback_max_passages == 10
    assert "seed" in tomllib.loads(path.read_text(encoding="utf-8"))
    models = settings.models
    for model in (models.extraction, models.gardener, models.synthesis, models.judge):
        assert model.temperature == 0
    for model in (models.extraction, models.gardener, models.synthesis):
        assert model.extra_body["seed"] == settings.seed


@pytest.mark.parametrize("path", CONFIGS, ids=lambda path: path.stem)
def test_config_names_the_key_variable_and_holds_no_key(path: Path) -> None:
    models = _load(path).models

    assert models.judge.api_key_env == "OPENAI_API_KEY"
    for model in (models.extraction, models.gardener, models.synthesis, models.judge):
        assert model.api_key is None
    assert not re.search(r"sk-[A-Za-z0-9_-]{8}", path.read_text(encoding="utf-8"))


def test_configs_differ_only_in_the_local_model() -> None:
    small, large = (_load(path) for path in CONFIGS)
    local = {"base_url", "model", "timeout_seconds"}
    excluded = {"models": {name: local for name in ("extraction", "gardener", "synthesis")}}

    assert small.model_dump(exclude=excluded) == large.model_dump(exclude=excluded)
    # eval-compare refuses runs whose judges differ.
    assert judge_identity(small) == judge_identity(large)


def _commands(path: Path) -> list[list[str]]:
    """The arguments of every ``agentmem`` command in shell blocks, code spans and headings."""
    text = path.read_text(encoding="utf-8")
    found: list[str] = []
    for language, body in _FENCE.findall(text):
        if language in ("bash", "sh", "shell", ""):
            found.extend(body.replace("\\\n", " ").splitlines())
    found.extend(" ".join(span.split()) for span in _SPAN.findall(_FENCE.sub("", text)))
    commands = []
    for line in found:
        words = line.strip().removeprefix("uv run ")
        if not words.startswith("agentmem "):
            continue
        # A synopsis: drop the optional parts and fill in the placeholders.
        while "[" in words:
            words, count = re.subn(r"\[[^\[\]]*\]", "", words)
            assert count, f"unbalanced brackets in {line!r}"
        words = words.replace("...", "")
        words = re.sub(r"\bBENCH\b", "drift", words)
        words = re.sub(r"\b[NS]\b", "1", words)
        commands.append(shlex.split(words, comments=True)[1:])
    return commands


@pytest.mark.parametrize("path", [PROTOCOL, USAGE], ids=lambda path: path.name)
def test_every_documented_command_parses(path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    commands = _commands(path)
    assert len(commands) > 10

    for argv in commands:
        # A command named without its arguments, as in "`agentmem eval` prints ...".
        bare = len(argv) == 1 and not argv[0].startswith("-")
        try:
            build_parser().parse_args([*argv, "--help"] if bare else argv)
        except SystemExit as stop:
            assert bare and stop.code == 0, f"does not parse: agentmem {shlex.join(argv)}"
        capsys.readouterr()


def test_protocol_commands_name_existing_configs_and_answer_before_judging() -> None:
    parsed = [build_parser().parse_args(argv) for argv in _commands(PROTOCOL) if len(argv) > 1]
    runs = [args for args in parsed if getattr(args, "benchmark", None)]
    assert runs
    for args in runs:
        assert args.no_judge and args.out
        assert (ROOT / args.eval_config).is_file()


def test_usage_covers_the_comparison_commands() -> None:
    text = USAGE.read_text(encoding="utf-8")

    for wanted in (
        "--group",
        "--sample",
        "--split",
        "--held-out",
        "--resume",
        "--no-judge",
        "eval-judge",
        "judge_token_limit",
        "judge-ledger.jsonl",
        "eval-compare",
        "eval-sample",
        "eval-agreement",
    ):
        assert wanted in text


def test_protocol_has_every_point() -> None:
    text = " ".join(PROTOCOL.read_text(encoding="utf-8").split())

    for heading in (
        "Hypotheses",
        "Datasets",
        "Systems",
        "Models",
        "Metrics",
        "Judge",
        "Small-model pass mark",
        "Spending limit",
        "Go/no-go rule",
        "Commands",
    ):
        assert re.search(rf"## \d+\. [^#]*{re.escape(heading)}", text), heading
    assert "| Approved by | Date | Commit |" in text
    assert "PROPOSAL" in text
    assert "OpenAI request rules are unverified" in text
    assert "pilot intervals will be wide" in text
    assert "3 LoCoMo conversations" in text
