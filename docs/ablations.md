# Ablation flags

Four flags switch parts of AgentMem off or replace them, to measure what each part
contributes (F-12). Each can be set in the `[ablation]` table of `agentmem.toml`, in an
`AGENTMEM_ABLATION__*` environment variable, or on the command line. Precedence, highest
first: command line, environment, TOML file, defaults. The flags in effect are recorded in the
run manifest (`runs.manifest`, and the eval output).

Global command-line flags go **before** the subcommand: `agentmem --overwrite-only ingest notes/`.

| Flag | TOML key | Environment variable | Default |
|---|---|---|---|
| `--disable-gardener` | `disable_gardener` | `AGENTMEM_ABLATION__DISABLE_GARDENER` | `false` |
| `--overwrite-only` | `overwrite_only` | `AGENTMEM_ABLATION__OVERWRITE_ONLY` | `false` |
| `--tiering-mode {all-small,tiered,frontier-only}` | `tiering_mode` | `AGENTMEM_ABLATION__TIERING_MODE` | `all-small` |
| `--source-fallback {auto,always,off}` | `source_fallback` | `AGENTMEM_ABLATION__SOURCE_FALLBACK` | `auto` |

An invalid `--tiering-mode` or `--source-fallback` exits with code 2.

## `--disable-gardener` (append-only)

No inline contradiction resolution after ingest and no Gardener job (`agentmem garden`,
`run_gardener_once`, the scheduler). A contradicting claim is stored next to the old one and both
stay `active`; nothing is superseded, merged, summarized or archived.

## `--overwrite-only`

The destructive baseline. When a single-valued predicate has contradicting claims, the oldest
claim row is overwritten in place with the newest claim's object and dates through
`Store.overwrite_claim_in_place`; the other rows are archived in place. No new version is
written, no `valid_to` is closed and no `SUPERSEDED_BY` link is added, so the history is lost.
Without this flag nothing calls `overwrite_claim_in_place`.

## `--tiering-mode`

Selects the `ModelRouter` mode:

- `all-small`: every task class uses its own small local model.
- `tiered`: synthesis uses the frontier model (`[models.frontier]`), the rest stay small.
- `frontier-only`: every task class uses the frontier model.

Modes that need the frontier model fail with a configuration error if it is not configured.

## `--source-fallback` (ADR-0012)

A fact that claim extraction misses (a constant in a three-line code file, say) is not in the
claims, so an answer built from claims alone cannot contain it. The answer step
(`MemoryEngine.answer`, used by `agentmem query` with a synthesis model and by the eval adapter)
can therefore also read **source passages**: chunks shown with their path and date. Only the
newest version of each source path is used, and a chunk whose claims the Gardener has already
superseded is left out, so the fallback does not bring back a historical value. With `--as-of`,
versions dated after that time are left out too.

- `off`: claims and community summaries only, one model call. This is the claims-only ablation.
- `always`: claims and passages, one model call.
- `auto` (default): ask with claims only. Passages are added, and a second call made, when there
  are no claims, when the best claim score (the highest cosine between the question and the claim
  statements) is below `[query] fallback_min_claim_score` (then the first call is skipped), or
  when the model replies `"answerable": false`. At most two calls per question.

`[query] fallback_max_passages` (default 5) caps the passages shown. Each eval result line records
`source_fallback`, `best_claim_score` and `cited_paths`; `summary.json` counts the answers made with
passages in `source_fallback_answers`. Compare `auto` with `off` by writing each run to its own
`--out`: `agentmem --source-fallback off eval drift --system agentmem --out eval/runs/drift-off`.
`agentmem query --debug` prints `source_fallback` and `best_claim_score`.
