# ADR-0006: CI on GitHub Actions with uv, ruff, mypy, pytest and a wheel check

Status: accepted (sprint 2, F-16). The sequencing (format last) is amended by ADR-0007: format first,
then CI, then everything else, with a `ci-ok` gate job. The rest still holds.

## Context
F-16 asks for CI on every push and pull request: lint, a type check, offline tests with coverage, and
a build check that confirms the package data ships. Part of the code is already built (S-001..S-037).
It passes `ruff check` with the `E,F,I,UP,B` rules, but it has never been run through `ruff format`, a
type checker or the `S` rules. AgentMem has no HTTP API. Its public entry points are the `agentmem`
CLI and, later, the MCP tools.

## Decision
- **Runner:** GitHub Actions, one workflow `.github/workflows/ci.yml`, `on: [push, pull_request]` for
  all branches, `permissions: contents: read`, a concurrency group that cancels superseded runs on the
  same ref, and no secrets. It runs on Linux only (`ubuntu-latest`). macOS stays an open question.
- **Install:** `astral-sh/setup-uv` (pinned major version), then `uv sync --frozen --extra dev`.
  Python matrix: `3.11` (required minimum) and `3.13`. The `embed` extra is **not** installed, so no
  model is downloaded, and `HF_HUB_OFFLINE=1` is set as a guard.
- **Jobs:** `lint` (`ruff check .` and `ruff format --check .`), `typecheck` (`mypy`), `test` (the
  matrix, `pytest --cov=agentmem --cov-report=term-missing --cov-report=xml`, with `coverage.xml`
  uploaded as an artifact) and `build` (`uv build`, `scripts/check_wheel.py`, then the installed-wheel
  smoke test). Any failing step fails the run.
- **Type checker: mypy, lenient globally and strict on new code.** `[tool.mypy]` in `pyproject.toml`
  sets `files = ["src/agentmem"]`, `python_version = "3.11"`, `plugins = ["pydantic.mypy"]`,
  `check_untyped_defs = true`, `warn_unused_ignores = true` and `warn_redundant_casts = true`.
  `ignore_missing_imports` is set only per module (`fastembed.*`, `networkx.*`). Modules not yet built
  (`agentmem.engine`, `agentmem.mcp_server`, `agentmem.gardener.*`, `agentmem.query.*`,
  `agentmem.ingest.pipeline`, `agentmem.ingest.watcher`, `agentmem.extract.resolver`,
  `agentmem.eval.harness`) get a `[[tool.mypy.overrides]]` with `disallow_untyped_defs = true` and
  `disallow_incomplete_defs = true`. Existing errors are fixed in code. A `# type: ignore[code]` is
  allowed only with an error code and a reason. No blanket module ignores.
- **Ruff security rules:** add `"S"` to `select`. The `tests/**` per-file ignores are `S101` (assert),
  `S603`/`S607` (subprocess in CLI tests) and `S108` (tmp paths). Findings in `src/` are fixed. Where a
  finding is a false positive, for example SQL built only from internal constant identifiers in
  `store/`, it gets a line-level `# noqa: S608` with a reason. `scripts/**` may ignore `S603`/`S607`.
- **Coverage:** `pytest-cov`, report only, no failing threshold yet. It is not added to `addopts`, so
  the local `uv run pytest -q` stays fast. CI passes the `--cov` flags.
- **Build check:** `uv build` produces an sdist and a wheel. `scripts/check_wheel.py <wheel>` asserts
  that every non-`.py` file under `src/agentmem/` (today `extract/predicates.toml` and
  `store/migrations/*.sql`) is in the wheel. Then `uv run --isolated --no-project --with <wheel>
  agentmem --help` must exit 0, and the same environment must run
  `python -c "from agentmem.store.migrate import load_migrations; assert load_migrations()"`.
- **Dev dependencies:** `mypy` and `pytest-cov` are added to the `dev` extra, and `uv.lock` is updated
  in the same story.

## Consequences
- The first `ruff format` run rewrites many files. It must be its own story, merged when no other
  story in the sprint has touched those files, or rebased first. Every later story must keep
  `ruff format --check` clean.
- `commands.yaml` `lint` keeps its current value until the tooling story merges (other worktrees would
  not have mypy yet). The follow-up is to make `lint` run `ruff check`, `ruff format --check` and `mypy`.
- New CLI commands and MCP tools carry their own entry-point tests (architecture §6). CI does not
  enforce this. Review does.
- Whether a green CI run is required before Mozart merges (`git.require_ci`) is the human's decision.
  Once CI is green on `main`, the recommendation is yes.
