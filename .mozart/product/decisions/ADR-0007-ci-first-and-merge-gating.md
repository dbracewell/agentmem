# ADR-0007: CI goes first in sprint 3, gates every merge, and is done only when it is green on GitHub

Status: accepted (sprint 3, F-16 revised 2026-12-15). Amends the sequencing in ADR-0006. The CI
content (jobs, tools, mypy settings and wheel check) in ADR-0006 still applies.

## Context
ADR-0006 scheduled the repo-wide `ruff format` story (S-049) to run *after* the other in-flight
stories (S-028, S-032, S-036, S-044..S-048 and others), so that it would not conflict with them. The
CI workflow (S-050) and the test backfill (S-051) depended on S-049. As a result, none of the three
ran in sprint 2, and no workflow exists on GitHub. The revised F-16 says CI is the top priority for
sprint 3. It must be planned before other feature work, and it counts as done only when a run is green
on GitHub, both on a pull request and on a push to `main`. The human has also set
`git.require_ci: true` in `.mozart/project.yaml`, so Mozart waits for checks before merging a PR.

The tooling half of E-9 is already on `mozart/integration` (S-041: mypy, pytest-cov, ruff `S`, and
`[tool.mypy]` config; S-042; S-043). What is missing is the format pass, the workflow and the tests.

## Decision
1. **Order is reversed: format, then CI, then everything else.** Sprint 3 starts with S-049, which
   runs alone with no other story in flight. Its dependencies on feature and hardening stories
   (S-028, S-032, S-036, S-044..S-048) are dropped. It formats the code as it stands and fixes any
   `ruff check` and mypy errors that arrived after S-041. S-050 (workflow) depends only on S-049.
   S-051 (test backfill) depends on S-049 and can run in parallel with S-050, because it touches only
   `tests/`. Every other story in sprint 3 depends on S-050.
2. **Bootstrap under `require_ci`.** S-049's PR is the last one merged without CI, because the
   workflow does not exist yet. That relies on Mozart's `ci_grace_seconds` behaviour when a PR has no
   checks. If Mozart blocks instead, the human merges S-049 by hand. S-050's own PR is the first one
   that runs the workflow: GitHub runs a workflow that is added in a same-repo PR on its
   `pull_request` event. That PR must be green to merge.
3. **One stable check name for gating.** `ci.yml` gets a final job `ci-ok` (`needs: [lint,
   typecheck, test, build]`, `if: always()`, which fails unless every needed job succeeded). Branch
   protection and Mozart both key on `ci-ok`, so later changes to the matrix or job names never
   change the required check. The workflow `name:` is `CI`, which the README badge uses.
4. **After S-050, CI is the format and type gate.** Once S-050 merges, every story PR must pass
   `ruff format --check`, `ruff check .` and `mypy` in CI. `commands.yaml` `lint` stays
   `uv run ruff check src tests`, so worktrees started before S-049 merged do not fail locally.
   Engineers run `uv run ruff format .` and `uv run mypy` before they push (both are in the project
   allow-list). CI enforces them.
5. **What "live" means, and who proves it.**
   - *PR run:* S-050 records in its story notes the URL of the green workflow run on its own PR into
     `mozart/integration`.
   - *Push to `main`:* the sprint-3 promote PR (`mozart/integration` → `main`) must show `ci-ok` green.
     After the human merges it, the push run on `main` must be green. Its URL
     (`gh run list --workflow ci.yml --branch main --limit 1`) goes in the sprint report. A story
     cannot satisfy this: its branch merges into `mozart/integration`, not `main`. So it is a
     sprint-exit criterion, owned by the Scrum Master and confirmed by the human.
   - Sprint 3 is not complete until both links are recorded.
6. **Branch protection (human, after the first green run).** Require the `ci-ok` check on `main`
   and `mozart/integration`. This needs repository admin rights, so the agents cannot do it.
7. **Open questions answered with defaults.** mypy stays non-strict globally and strict on new
   modules (ADR-0006). Coverage is reported only, with no threshold. Linux only (`ubuntu-latest`);
   macOS stays open.

## Consequences
- Sprint 3 starts serially (S-049, then S-050 with S-051 alongside) before it can fan out. That
  costs some parallelism at the start, but no story can then merge format or type debt.
- In-flight branches created before S-049 need a rebase and a `ruff format` before their PRs pass
  CI. Stories still `ready` (not started) are unaffected.
- Every engineer story's definition of done now includes a green `ci-ok` on its PR, not just local
  `uv run pytest -q`.
- MCP tool tests (part of S-051's acceptance criteria) cannot be written until F-11 lands (S-026).
  S-051 covers the CLI commands that exist (`init`, `ingest`, `--help`, `--version`, `-v`, bad flag).
  S-026 and each later command story add their own entry-point tests (architecture §6).
