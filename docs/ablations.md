# Ablation flags

Three flags switch parts of AgentMem off or replace them, to measure what each part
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

An invalid `--tiering-mode` exits with code 2.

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
