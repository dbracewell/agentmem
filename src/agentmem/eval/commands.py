"""The ``eval-*`` subcommands of the ``agentmem`` command line."""

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

from agentmem.eval import compare, human_check
from agentmem.eval.runs import RunDir, write_json


def add_commands(subparsers: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add the subcommands to ``agentmem``."""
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
