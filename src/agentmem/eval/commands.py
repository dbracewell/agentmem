"""The ``eval-*`` subcommands of the ``agentmem`` command line."""

import argparse
import logging
import sys
from dataclasses import asdict
from pathlib import Path

from agentmem.config import SettingsValidationError, load_settings, model_endpoints
from agentmem.eval import compare, harness, human_check, judging
from agentmem.eval.runs import RunDir, write_json
from agentmem.llm.base import LLMError

logger = logging.getLogger(__name__)


def add_commands(subparsers: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add the subcommands to ``agentmem``."""
    grade = subparsers.add_parser(
        "eval-judge", help="grade the saved answers of runs that have no verdict"
    )
    grade.add_argument("runs", nargs="+", metavar="RUN", help="run directory")
    grade.add_argument(
        "--config", dest="eval_config", metavar="CFG", help="config file (as the global --config)"
    )
    grade.add_argument(
        "--sample", type=int, metavar="N", help="grade N answers in total, drawn from the runs"
    )
    grade.add_argument(
        "--seed", type=int, metavar="S", help="seed for --sample (default: seed in the config)"
    )
    grade.add_argument(
        "--rejudge", action="store_true", help="drop all old verdicts first and grade again"
    )
    grade.set_defaults(run=_judge)
    sample = subparsers.add_parser(
        "eval-sample", help="draw answers from runs for a blind human check of the judge"
    )
    sample.add_argument("runs", nargs="+", metavar="RUN", help="run directory")
    sample.add_argument("--n", type=int, required=True, metavar="N", help="answers to draw")
    sample.add_argument("--seed", type=int, required=True, metavar="S", help="random seed")
    sample.add_argument("--out", required=True, metavar="DIR", help="output directory")
    sample.set_defaults(run=_sample)
    agree = subparsers.add_parser(
        "eval-agreement", help="compare the human verdicts of a sample with the judge's"
    )
    agree.add_argument("directory", metavar="DIR", help="directory written by eval-sample")
    agree.set_defaults(run=_agreement)
    versus = subparsers.add_parser(
        "eval-compare", help="compare finished runs question by question"
    )
    versus.add_argument("base", metavar="BASE", help="run directory to compare against")
    versus.add_argument("runs", nargs="+", metavar="RUN", help="run directory")
    versus.add_argument("--json", metavar="FILE", help="also write the comparison as JSON")
    versus.set_defaults(run=_compare)


def _judge(args: argparse.Namespace) -> int:
    if args.sample is not None and args.sample < 1:
        print("agentmem: error: --sample must be at least 1", file=sys.stderr)
        return 2
    try:
        settings = load_settings(args.eval_config or args.config, overrides={"db_path": args.db})
    except SettingsValidationError as error:
        for line in str(error).split("\n"):
            print(f"agentmem: error: {_printable(line)}", file=sys.stderr)
        return 2
    created: list[judging.Judge] = []

    def create_judge() -> judging.Judge:
        endpoint = model_endpoints(settings)["judge"]
        print(
            f"agentmem: model judge: {_printable(endpoint['host'])} "
            f"model={_printable(endpoint['model'])}",
            file=sys.stderr,
        )
        created.append(harness.create_judge(settings))
        return created[-1]

    try:
        tally = judging.judge_runs(
            [Path(run) for run in args.runs],
            settings,
            create_judge,
            sample=args.sample,
            seed=settings.seed if args.seed is None else args.seed,
            rejudge=args.rejudge,
        )
    except judging.JudgingStopped as stop:
        if stop.nothing_changed:
            hint = "nothing was changed; run the same command again"
        else:
            _print_tally(stop.tally)
            hint = (
                "the answers are saved; run agentmem eval-judge with the same runs and config, "
                "without --rejudge"
            )
        print(f"agentmem: error: {_printable(stop)}. Then: {hint}", file=sys.stderr)
        return 1
    except judging.JudgingError as error:
        print(f"agentmem: error: {_printable(error)}", file=sys.stderr)
        return 2 if isinstance(error, judging.JudgingRefused) else 1
    except LLMError as error:
        print(f"agentmem: error: {_printable(error)}", file=sys.stderr)
        return 1
    finally:
        for judge in created:
            _close_quietly(judge)
    _print_tally(tally)
    return 0


def _print_tally(tally: judging.Tally) -> None:
    print(f"graded {tally.graded} answer(s), judge_errors {tally.errors}")
    _print_tokens(tally)


def _print_tokens(tally: judging.Tally) -> None:
    used = tally.usage
    if used is None:
        print(f"tokens used: {'unknown' if tally.answers else 0}")
        return
    total = used.prompt_tokens + used.completion_tokens
    average = f"{total / tally.graded:.1f}" if tally.graded else "n/a"
    print(
        f"tokens used: {total} (prompt {used.prompt_tokens}, "
        f"completion {used.completion_tokens}); average per answer {average}"
    )
    if used.calls_without_usage:
        print(
            f"{used.calls_without_usage} call(s) reported no token counts; "
            "the numbers above are too low"
        )


def _close_quietly(judge: judging.Judge) -> None:
    close = getattr(judge, "close", None)
    if close is None:
        return
    try:
        close()
    except Exception as error:
        # Only the class: HTTP client messages can carry secrets.
        logger.error("closing the judge failed: %s", type(error).__name__)


def _compare(args: argparse.Namespace) -> int:
    try:
        result = compare.compare(RunDir(Path(args.base)), [RunDir(Path(run)) for run in args.runs])
    except compare.CompareError as error:
        print(f"agentmem: error: {_printable(error)}", file=sys.stderr)
        return 2 if isinstance(error, compare.RefusedError) else 1
    if args.json:
        write_json(Path(args.json), asdict(result))
    print(compare.render_markdown(result))
    return 0


def _sample(args: argparse.Namespace) -> int:
    try:
        human_check.write_sample(
            [Path(run) for run in args.runs], args.n, args.seed, Path(args.out)
        )
    except human_check.HumanCheckError as error:
        return _fail(error)
    answers = Path(args.out) / human_check.ANSWERS_FILE
    print(f"wrote {args.n} answer(s) to {_printable(answers)}")
    print("fill human_verdict with correct or incorrect; do not open key.json before that")
    return 0


def _agreement(args: argparse.Namespace) -> int:
    try:
        result = human_check.agreement(Path(args.directory))
    except human_check.HumanCheckError as error:
        return _fail(error)
    for name, score in [("overall", result.overall), *result.systems.items()]:
        print(
            f"{_printable(name)}: compared {score.compared}, "
            f"agreement {_number(score.agreement)}, kappa {_number(score.kappa)}"
        )
    print(f"rows left empty: {result.empty}")
    return 0


def _fail(error: human_check.HumanCheckError) -> int:
    print(f"agentmem: error: {_printable(error)}", file=sys.stderr)
    return 2 if isinstance(error, human_check.SampleUsageError) else 1


def _number(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _printable(text: object) -> str:
    """Names and paths are untrusted: keep control characters away from the terminal."""
    return "".join(c if c.isprintable() else "?" for c in str(text))
