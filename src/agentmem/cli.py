"""The ``agentmem`` command line. Subcommands are added by later stories.

Exit codes: 0 on success, 2 on usage errors (from ``argparse``), 1 on runtime errors.
"""

import argparse
import json
import logging
import os
import sys
import threading
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from agentmem import __version__
from agentmem.config import (
    DEFAULT_CONFIG_FILE,
    ConfigError,
    Settings,
    SettingsValidationError,
    TieringMode,
    expand_user,
    load_settings,
    model_endpoints,
)
from agentmem.embed.base import EmbedderError
from agentmem.engine import MemoryEngine
from agentmem.eval import commands as eval_commands
from agentmem.eval import harness, selection
from agentmem.eval.datasets._common import DatasetError
from agentmem.eval.datasets.errors import DatasetError as ErrorsDatasetError
from agentmem.eval.judging import JudgingError, judge_budget
from agentmem.gardener.dedup import MergeError
from agentmem.gardener.jobs import job_names, unknown_jobs
from agentmem.ingest.watcher import SourceWatcher
from agentmem.llm.base import LLMError
from agentmem.llm.routing import TaskClass, build_router
from agentmem.logging import configure_logging
from agentmem.models import ClaimStatus, IngestReport
from agentmem.store.base import StoreError

logger = logging.getLogger(__name__)

_CONFIG_TEMPLATE = """\
# AgentMem configuration. Every key that is left out keeps its default.

db_path = {db_path}

# Folders to watch; repeat the table for more than one.
# [[sources]]
# path = "~/notes"
# kind = "markdown"        # markdown | pdf | code | text; omit for every supported type

[embedding]
# "fastembed" needs the 'embed' extra; "hashing" needs no model. A database keeps the
# embedding settings it was created with.
provider = "fastembed"
model = "BAAI/bge-small-en-v1.5"
dim = 384

# The local OpenAI-compatible endpoint that extracts claims.
# [models.extraction]
# base_url = "http://localhost:8080/v1"
# model = "qwen2.5-7b-instruct"
"""


class _UsageError(Exception):
    """A usage problem, such as an unusable model configuration: exit code 2."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentmem",
        description="Local-first bitemporal knowledge graph and memory for agents.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "-v", "--verbose", action="count", default=0, help="log more to stderr (repeatable)"
    )
    parser.add_argument(
        "--config", metavar="PATH", help=f"config file (default: ./{DEFAULT_CONFIG_FILE})"
    )
    parser.add_argument("--db", metavar="PATH", help="database file (overrides the config)")

    parser.add_argument(
        "--disable-gardener", action="store_true", default=None, help="run no Gardener jobs"
    )

    parser.add_argument(
        "--overwrite-only",
        action="store_true",
        default=None,
        help="ablation: resolve contradictions by overwriting the old claim row (no history)",
    )
    parser.add_argument(
        "--tiering-mode",
        choices=[mode.value for mode in TieringMode],
        default=None,
        help="ablation: which models serve which tasks (default: all-small)",
    )

    parser.add_argument(
        "--source-fallback",
        choices=["auto", "always", "off"],
        default=None,
        help="ablation: show source passages to the answer step when claims are not enough "
        "(auto, the default), always, or never (off: claims only)",
    )

    commands = parser.add_subparsers(title="commands", metavar="COMMAND")
    init = commands.add_parser("init", help="create the database and a default config file")
    init.set_defaults(run=_init)
    ingest = commands.add_parser("ingest", help="ingest files and directories once")
    ingest.add_argument("paths", nargs="+", metavar="PATH")
    ingest.set_defaults(run=_ingest)
    watch = commands.add_parser("watch", help="ingest the configured sources, then follow changes")
    watch.set_defaults(run=_watch)
    serve = commands.add_parser(
        "serve", help="run the MCP stdio server with the watcher and the Gardener"
    )
    serve.set_defaults(run=_serve)
    evaluate = commands.add_parser("eval", help="run a benchmark against the configured system")
    evaluate.add_argument("benchmark", metavar="BENCH", choices=sorted(harness.BENCHMARKS))
    evaluate.add_argument(
        "--config", dest="eval_config", metavar="CFG", help="config file (as the global --config)"
    )
    evaluate.add_argument("--limit", type=int, metavar="N", help="process at most N items")
    evaluate.add_argument(
        "--group",
        action="append",
        metavar="ID",
        help="only the questions of this group, such as a LoCoMo conversation (repeatable)",
    )
    evaluate.add_argument(
        "--sample", type=int, metavar="N", help="N questions chosen by a seeded hash of their ids"
    )
    evaluate.add_argument(
        "--seed", type=int, metavar="S", help="seed for --sample (default: seed in the config)"
    )
    evaluate.add_argument(
        "--split",
        choices=selection.SPLITS,
        help=f"only one side of {selection.SPLITS_PATH} (locomo, longmemeval)",
    )
    evaluate.add_argument(
        "--held-out", action="store_true", help="allow the run to ask held-out questions"
    )
    evaluate.add_argument(
        "--out",
        metavar="DIR",
        help=f"output directory (default: a new {harness.DEFAULT_OUT}/BENCH-SYSTEM-TIME)",
    )
    existing = evaluate.add_mutually_exclusive_group()
    existing.add_argument(
        "--resume",
        action="store_true",
        help="go on with the run in --out: keep its answers, try the other questions",
    )
    existing.add_argument("--overwrite", action="store_true", help="replace the run in --out")
    evaluate.add_argument(
        "--no-judge",
        action="store_true",
        help="only answer; grade the saved answers later with eval-judge",
    )
    evaluate.add_argument(
        "--data", metavar="PATH", help="dataset file or directory (default: eval/data)"
    )
    evaluate.add_argument(
        "--system",
        choices=["vector_rag", "agentmem"],
        help="memory system to benchmark (default: eval.system in the config)",
    )
    evaluate.set_defaults(run=_eval)
    eval_commands.add_commands(commands)
    garden = commands.add_parser("garden", help="run the Gardener jobs")
    garden.add_argument(
        "--job", action="append", metavar="NAME", help=f"job to run (repeatable): {_job_help()}"
    )
    garden.add_argument("--once", action="store_true", help="run once and exit (the default)")
    garden.set_defaults(run=_garden)
    merges = commands.add_parser("merges", help="audit or undo entity merges")
    merge_commands = merges.add_subparsers(title="merge commands", metavar="ACTION", required=True)
    merge_commands.add_parser("list", help="list merges").set_defaults(run=_merges_list)
    undo = merge_commands.add_parser("undo", help="undo a merge")
    undo.add_argument("merge_id", metavar="MERGE_ID")
    undo.set_defaults(run=_merges_undo)
    query = commands.add_parser("query", help="search the memory")
    query.add_argument("text", metavar="TEXT")
    query.add_argument("--as-of", type=_iso_time, metavar="ISO", help="claims valid at this time")
    query.add_argument(
        "--known-at", type=_iso_time, metavar="ISO", help="only what was recorded by this time"
    )
    query.add_argument("--debug", action="store_true", help="print the query type")
    query.set_defaults(run=_query)
    timeline = commands.add_parser("timeline", help="print the history of a subject")
    timeline.add_argument("subject", metavar="SUBJECT")
    timeline.add_argument("predicate", nargs="?", metavar="PREDICATE")
    timeline.set_defaults(run=_timeline)
    return parser


def _iso_time(value: str) -> datetime:
    """An ISO 8601 date or datetime; without a zone it is UTC."""
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"not an ISO 8601 date or datetime: {_printable(value[:40])!r}"
        ) from None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _job_help() -> str:
    return ", ".join(job_names())


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.verbose)
    if not hasattr(args, "run"):
        parser.print_help()
        return 0
    try:
        return args.run(args)
    except _UsageError as error:
        _error(" ".join(str(error).split()))
        return 2
    except (ConfigError, StoreError, EmbedderError, OSError) as error:
        _error(str(error))
    except Exception as error:
        logger.debug("command failed", exc_info=True)
        _error(f"{type(error).__name__}: {error}")
    return 1


def _init(args: argparse.Namespace) -> int:
    config = expand_user(Path(args.config or DEFAULT_CONFIG_FILE))
    created = _write_config(config, args.db)
    settings = _load(args)
    existed = os.path.exists(settings.db_path)
    with MemoryEngine.open(settings):
        pass
    print(f"{'created' if created else 'kept existing'} config {_printable(config)}")
    print(f"{'kept existing' if existed else 'created'} database {_printable(settings.db_path)}")
    return 0


def _ingest(args: argparse.Namespace) -> int:
    total_failed = False
    config = args.config or DEFAULT_CONFIG_FILE
    with _open_engine(_load(args)) as engine:
        for path in args.paths:
            try:
                report = engine.ingest_path(path, skip=[config])
            except (OSError, ValueError) as error:
                _error(str(error))
                total_failed = True
                continue
            _print_report(path, report)
            total_failed = total_failed or bool(report.errors)
    return 1 if total_failed else 0


def _watch(args: argparse.Namespace) -> int:
    settings = _load(args)
    if not settings.sources:
        print(
            "agentmem: error: no sources are configured; add a [[sources]] table to the config",
            file=sys.stderr,
        )
        return 2
    with _open_engine(settings) as engine:
        watcher = SourceWatcher(
            engine, settings.sources, debounce_seconds=settings.ingest.debounce_seconds
        )
        _print_report("reconcile", watcher.reconcile())
        print(f"watching {len(settings.sources)} source(s); press Ctrl-C to stop", flush=True)
        watcher.start()
        try:
            watcher.wait()
        except KeyboardInterrupt:
            pass
        finally:
            watcher.stop()
    return 0


def _serve(args: argparse.Namespace) -> int:
    """MCP on the main thread (stdout is its channel), the watcher and Gardener in threads."""
    from agentmem.mcp_server import build_server

    settings = _load(args)
    with _open_engine(settings) as engine:
        watcher: SourceWatcher | None = None
        reconciler: threading.Thread | None = None
        gardener = None if settings.ablation.disable_gardener else engine.gardener()
        try:
            if settings.sources:
                watcher = SourceWatcher(
                    engine, settings.sources, debounce_seconds=settings.ingest.debounce_seconds
                )
                watcher.start()
                reconciler = threading.Thread(
                    target=_reconcile, args=(watcher,), name="agentmem-reconcile", daemon=True
                )
                reconciler.start()
            if gardener is not None:
                gardener.start()
            server = build_server(engine, max_observation_chars=settings.max_observation_chars)
            server.run("stdio")
        except KeyboardInterrupt:
            pass
        finally:
            if gardener is not None:
                gardener.stop()
            if watcher is not None:
                watcher.stop()
            if reconciler is not None:
                reconciler.join(5.0)
    return 0


def _reconcile(watcher: SourceWatcher) -> None:
    try:
        report = watcher.reconcile()
        logger.info(
            "reconciled sources: %d ingested, %d errors", report.files_ingested, len(report.errors)
        )
    except Exception:
        logger.exception("reconcile failed")


def _eval(args: argparse.Namespace) -> int:
    if args.limit is not None and args.limit < 0:
        print("agentmem: error: --limit must not be negative", file=sys.stderr)
        return 2
    if args.resume and not args.out:
        print("agentmem: error: --resume needs --out, the run to go on with", file=sys.stderr)
        return 2
    settings = _load(args, args.eval_config or args.config)
    if args.system:
        settings = settings.model_copy(
            update={"eval": settings.eval.model_copy(update={"system": args.system})}
        )
    data = Path(args.data) if args.data else None
    out = Path(args.out) if args.out else harness.default_out(args.benchmark, settings.eval.system)
    system: object | None = None
    judge: object | None = None
    for task, endpoint in model_endpoints(settings).items():
        if args.no_judge and task == "judge":
            continue
        keys = ",".join(endpoint["extra_body_keys"]) or "-"
        print(
            f"agentmem: model {task}: {_printable(endpoint['host'])} "
            f"model={_printable(endpoint['model'])} timeout={endpoint['timeout_seconds']}s "
            f"max_tokens={endpoint['max_tokens']} extra_body_keys={_printable(keys)}",
            file=sys.stderr,
        )
    try:
        seed = settings.seed if args.seed is None else args.seed
        groups = sorted(set(args.group or ()))
        # Everything that can be refused is refused here, before any model is set up.
        chosen = selection.prepare(
            lambda limit: harness.load_items(args.benchmark, data, limit),
            args.benchmark,
            groups=groups,
            sample=args.sample,
            seed=seed,
            limit=args.limit,
            split=args.split,
            allow_held_out=args.held_out,
        )
        selected: dict[str, object] = {
            "groups": groups or None,
            "sample": args.sample,
            "seed": None if args.sample is None else seed,
            "split": args.split,
            "limit": args.limit,
        }
        earlier = harness.check_output(
            out,
            args.benchmark,
            settings,
            questions=chosen.questions,
            limit=args.limit,
            selection=selected,
            resume=args.resume,
            overwrite=args.overwrite,
        )
        judging = not args.no_judge
        if judging and earlier is not None and earlier.judged_by_another(settings):
            judging = False
            print(
                "agentmem: warning: the run has verdicts from another judge, so new answers are "
                "not judged; run agentmem eval-judge --rejudge to grade all with this one",
                file=sys.stderr,
            )
        if judging:
            judge_budget(settings)  # a remote judge that may not start stops the command here
        print(f"agentmem: writing the run to {_printable(out)}", file=sys.stderr)
        system = harness.create_system(settings)
        judge = harness.create_judge(settings) if judging else None
        result = harness.run_benchmark(
            args.benchmark,
            chosen.items,
            system,
            judge,
            settings,
            out,
            limit=args.limit,
            selection=selected,
            held_out=chosen.held_out,
            questions=chosen.questions,
            resume=args.resume,
            overwrite=args.overwrite,
        )
    except (selection.SelectionError, harness.RunRefused) as error:
        _error(str(error))
        return 2
    except (DatasetError, ErrorsDatasetError) as error:
        hint = harness.DOWNLOAD_HINTS.get(args.benchmark)
        _error(f"{error}. {hint}" if hint else str(error))
        return 1
    except (harness.EvalError, LLMError) as error:
        _error(str(error))
        return 1
    except JudgingError as error:
        _error(f"{error}; or pass --no-judge to only answer")
        return 1
    finally:
        _close_quietly(system)
        _close_quietly(judge)
    summary = result.summary
    extraction_failed = summary.get("extraction_failed", 0)
    failed_note = (
        f", extraction_failed {extraction_failed}"
        if isinstance(extraction_failed, int)
        and not isinstance(extraction_failed, bool)
        and extraction_failed > 0
        else ""
    )
    if summary["judge_errors"]:
        failed_note += f", judge_errors {summary['judge_errors']}"
    judged = (
        f"judge accuracy {summary['judge_accuracy']}" if judging else "not judged (see eval-judge)"
    )
    print(
        f"{args.benchmark}: {summary['items']} item(s), {summary['errors']} failed{failed_note}; "
        f"{judged}; results in {_printable(out)}"
    )
    if result.judging_stopped is not None:
        _error(
            f"{result.judging_stopped}. The run is incomplete; its answers are saved. Then run "
            f"agentmem eval-judge {out} with the same config"
        )
        return 1
    return 0


def _close_quietly(resource: object | None) -> None:
    """Call ``close()`` if the object has one; a failure to close is logged, not raised.

    Only the exception class is logged: HTTP client messages and tracebacks can carry secrets.
    """
    close = getattr(resource, "close", None)
    if close is None:
        return
    try:
        close()
    except Exception as close_error:
        logger.error("closing %s failed: %s", type(resource).__name__, type(close_error).__name__)


def _garden(args: argparse.Namespace) -> int:
    names = args.job
    unknown = unknown_jobs(names or [])
    if unknown:
        print(
            f"agentmem: error: unknown job {_printable(', '.join(unknown))}; "
            f"choose from {_job_help()}",
            file=sys.stderr,
        )
        return 2
    settings = _load(args)
    if settings.ablation.disable_gardener:
        print("gardener is disabled: no jobs run")
        return 0
    failed = False
    with _open_engine(settings) as engine:
        for run in engine.run_gardener_once(names).runs:
            if run.error:
                failed = True
                print(f"{run.job}: FAILED: {_printable(run.error)}")
            else:
                stats = ", ".join(f"{k}={v}" for k, v in sorted(run.stats.items()))
                print(f"{run.job}: ok ({_printable(stats)})")
    return 1 if failed else 0


def _merges_list(args: argparse.Namespace) -> int:
    with MemoryEngine.open(_load(args)) as engine:
        merges = engine.list_merges()
    if not merges:
        print("no merges")
    for m in merges:
        status = f" undone={m.undone_at.isoformat()}" if m.undone_at else ""
        print(
            f"{_printable(m.merge_id)} winner={_printable(m.winner_id)} "
            f"losers={_printable(','.join(m.loser_ids))} score={m.score:.3f} "
            f"reason={_printable(m.reason)}{status}"
        )
    return 0


def _merges_undo(args: argparse.Namespace) -> int:
    with MemoryEngine.open(_load(args)) as engine:
        try:
            record = engine.undo_merge(args.merge_id)
        except MergeError as error:
            _error(str(error))
            return 1
    print(f"undid merge {_printable(record.merge_id)}: restored {len(record.loser_ids)} entities")
    return 0


def _query(args: argparse.Namespace) -> int:
    with _open_engine(_load(args)) as engine:
        result = engine.search(args.text, as_of=args.as_of, known_at=args.known_at)
    if args.debug:
        route = f"{result.route} (fell back from {result.query_type})" if result.fell_back else ""
        print(f"query type: {result.query_type}")
        print(f"route: {route or result.route}")
        score = "none" if result.best_claim_score is None else f"{result.best_claim_score:.3f}"
        print(f"source_fallback: {str(result.source_fallback).lower()}")
        print(f"best_claim_score: {score}")
    if result.answer is not None:
        print(f"answer: {_printable(' '.join(result.answer.split()))}")
        if result.cited_claim_ids:
            print(f"cited claims: {', '.join(_printable(c) for c in result.cited_claim_ids)}")
        if result.cited_passages:
            paths = dict.fromkeys(p.path for p in result.cited_passages)
            print(f"cited sources: {', '.join(_printable(p) for p in paths)}")
    if not (result.snippets or result.claims or result.communities):
        print("no results")
        return 0
    if result.communities:
        print("communities:")
        for com in result.communities:
            text = " ".join(com.summary.split())
            if len(text) > 200:
                text = text[:200] + "..."
            print(f"  [{com.score:.3f}] {_printable(text)}")
    if result.snippets:
        print("snippets:")
        for s in result.snippets:
            text = " ".join(s.text.split())
            if len(text) > 200:
                text = text[:200] + "..."
            print(f"  [{s.score:.3f}] {_printable(s.path)}: {_printable(text)}")
    if result.claims:
        print("claims:")
        for c in result.claims:
            until = f" until {c.valid_to.isoformat()}" if c.valid_to else ""
            print(
                f"  {_printable(c.subject)} {_printable(c.predicate)} {_printable(c.object)} "
                f"(from {c.valid_from.isoformat()}{until}; confidence {c.confidence:.2f})"
            )
            for p in c.provenance:
                print(f"    source: {_printable(p.path)}")
    return 0


def _timeline(args: argparse.Namespace) -> int:
    with _open_engine(_load(args)) as engine:
        result = engine.timeline(args.subject, args.predicate)
    if result.canonical_name is None:
        _error(f"subject not found: {_printable(args.subject)}")
        return 1
    print(f"{_printable(result.canonical_name)}")
    if not result.entries:
        print("no claims")
        return 0
    for c in sorted(result.entries, key=lambda e: (e.valid_from, e.tx_from)):
        until = c.valid_to.isoformat() if c.valid_to else "now"
        marker = f" [superseded by {c.superseded_by}]" if c.superseded_by else ""
        if c.status != ClaimStatus.ACTIVE and not marker:
            marker = f" [{c.status}]"
        print(
            f"{c.valid_from.isoformat()} .. {until}  {_printable(c.predicate)} = "
            f"{_printable(c.object)}{marker}"
        )
    return 0


def _open_engine(settings: Settings) -> MemoryEngine:
    """Open the engine with the model router the settings describe (none: chunks stay pending)."""
    try:
        router = build_router(settings)
    except ConfigError as error:
        raise _UsageError(str(error)) from None
    try:
        synthesis = router.client(TaskClass.SYNTHESIS) if router is not None else None
        return MemoryEngine.open(settings, router=router, synthesis_llm=synthesis, own_router=True)
    except BaseException:
        if router is not None:
            router.close()
        raise


def _load(args: argparse.Namespace, config: str | os.PathLike[str] | None = None) -> Settings:
    overrides: dict[str, object] = {"db_path": args.db}
    ablation: dict[str, object] = {}
    if args.disable_gardener:
        ablation["disable_gardener"] = True
    if args.overwrite_only:
        ablation["overwrite_only"] = True
    if args.tiering_mode is not None:
        ablation["tiering_mode"] = args.tiering_mode
    if args.source_fallback is not None:
        ablation["source_fallback"] = args.source_fallback
    if ablation:
        overrides["ablation"] = ablation
    try:
        return load_settings(config if config is not None else args.config, overrides=overrides)
    except SettingsValidationError as error:
        raise _UsageError(str(error)) from None


def _write_config(path: Path, db_path: str | None) -> bool:
    """Write the default config file unless something is already at ``path``."""
    default = Settings.model_fields["db_path"].default
    # A JSON string is a valid TOML string.
    value = json.dumps(str(db_path if db_path is not None else default), ensure_ascii=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        # Private, as the user may add an API key. O_EXCL never overwrites or follows a link.
        handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return False
    with os.fdopen(handle, "w", encoding="utf-8") as file:
        file.write(_CONFIG_TEMPLATE.format(db_path=value))
    return True


def _print_report(path: str, report: IngestReport) -> None:
    print(
        f"{_printable(path)}: {report.files_ingested} ingested, "
        f"{report.files_unchanged} unchanged, {report.files_skipped} skipped; "
        f"chunks: {report.chunks_added} added, {report.chunks_reused} reused; "
        f"claims: {report.claims_added} added, {report.claims_superseded} superseded, "
        f"{report.claims_retracted} retracted"
    )
    for problem in report.errors:
        _error(f"{problem.path}: {problem.message}")


def _printable(text: object) -> str:
    """File names are untrusted: keep control characters away from the terminal."""
    return "".join(c if c.isprintable() else "?" for c in str(text))


def _error(message: str) -> None:
    # Line breaks are kept: configuration errors list one problem per line.
    lines = "\n".join(_printable(line) for line in message.split("\n"))
    print(f"agentmem: error: {lines}", file=sys.stderr)
