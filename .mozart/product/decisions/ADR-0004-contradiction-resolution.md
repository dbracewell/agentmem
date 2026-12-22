# ADR-0004: Rule-based contradiction resolution with a predicate cardinality registry

Status: accepted (v1)

## Context
F-6 must close superseded claims, avoid false contradictions on multi-valued predicates, and make
"now" queries correct soon after an observation is added via MCP.

## Decision
- Predicates are open vocabulary, normalized to snake_case with a synonym map in
  `src/agentmem/extract/predicates.toml`, which also declares cardinality (`single`/`multi`).
  Unknown predicates default to `multi` (no contradictions) — configurable.
- Conflicts only on `(canonical subject, predicate)` with cardinality `single`. Winner = later
  `valid_from`; tie → later `tx_from`; near-equal confidence → `needs_review`. Same object = corroboration.
  An older new claim is inserted as already superseded.
- The resolver (`gardener/contradictions.py`) runs inline for the keys touched by each ingest or
  observation (cheap, no LLM) and in the Gardener sweep (unconsolidated claims, post-merge keys).
- `--disable-gardener` disables both; `--overwrite-only` replaces in place.

## Consequences
- Deterministic and testable; no LLM needed for core correctness.
- Cardinality quality depends on the registry; an LLM-assisted cardinality guess can be added later.
