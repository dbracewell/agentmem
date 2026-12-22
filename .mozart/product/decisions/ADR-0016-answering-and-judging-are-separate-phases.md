# ADR-0016: Answering and judging are separate, resumable phases of a run

Status: proposed (F-13, F-21, 2026-12-22)

## Context
A run answers and judges each question in one step. If the judge fails, the harness throws the
prediction away. That was acceptable with a free local judge. With a paid judge and answer runs that take
hours it is not, and F-21 needs three things a single step cannot give: a trial that grades 50 saved
answers, no pilot judging before the spending limit is set, and a human check of saved answers. A crash
also loses every answer of a grouped benchmark, because its lines are written only at the end.

## Decision
1. **The result lines are the source of truth.** Each question's line is written as soon as it is
   answered, and each ingest gets a line in `ingests.jsonl`. `summary.json` is computed from those files
   only, so it can be rebuilt after a resume or later judging.
2. **Judging can be skipped and done later.** `agentmem eval BENCH` still judges by default.
   `--no-judge` only answers. `agentmem eval-judge RUN...` fills in missing verdicts.
3. **System failures and judge failures are different fields.** `error` means the system gave no answer.
   `judge_error` means the answer is kept and has no verdict yet. Neither counts as a wrong answer in
   `judge_accuracy`, and both are counted in the summary and printed.
4. **`--resume` continues a run only if it is the same run.** The manifest is written at the start.
   Resume refuses if the benchmark, system, question selection, answer configuration or git commit
   differs. Judge settings are not part of the answer configuration. Finished questions are kept and
   errored ones are tried again, with an `attempts` count.
5. **No silent overwrite.** An output directory that already holds a run is refused without `--resume` or
   `--overwrite`. Without `--out`, each run gets its own directory.

## Consequences
- A judge outage or an exhausted quota costs only a later `eval-judge`, never a new ingest.
- Resuming re-ingests a conversation that still has open questions. The in-memory store is not saved.
- Existing tests that expect a judge failure in `error`, or a rerun into the same `--out`, change.
- Refusing on a different commit means a run cannot be finished after a bug fix. That is intended: one
  run must not mix two versions of the code.
