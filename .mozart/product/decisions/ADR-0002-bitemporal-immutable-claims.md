# ADR-0002: Immutable claim versions and canonical-id entity merges

Status: accepted (v1)

## Context
F-2 requires "what was true at T" (valid time) and "what did the system believe at K" (transaction
time). F-5/F-6 require merges and supersessions without losing history, ideally undoable.

## Decision
- Claims are stored as immutable version rows keyed by `version_id`, grouped by a stable `claim_id`.
  The only mutation allowed is closing `tx_to` on the current row; every change inserts a new row.
- Valid time (`valid_from`/`valid_to`, with a precision field) and transaction time (`tx_from`/`tx_to`)
  are both on every row, UTC, microsecond resolution.
- Entity merges never rewrite claims. `entities.canonical_id` (flattened) points at the winner; all
  claim queries resolve subjects/objects through it. A `merges` row records winner/losers; undo resets
  `canonical_id` and reopens supersessions tagged `cause='merge:<id>'`.
- Deleted sources retract claims (new version, `status='retracted'`) instead of deleting them.

## Consequences
- Full bitemporal queries are simple predicates on two intervals.
- Tables grow with every change; acceptable for local corpora. Decay archives rather than deletes.
- Every claim read must join `entities` for `canonical_id` — centralised in `store/temporal.py`.
- `--overwrite-only` (ablation) is the single deliberate exception and uses UPDATE in place.
