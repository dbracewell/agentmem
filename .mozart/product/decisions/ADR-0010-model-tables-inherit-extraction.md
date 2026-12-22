# ADR-0010: Unset `[models.*]` tables inherit from `[models.extraction]`

Status: accepted (2026-12-21, F-18)

## Context
Each `[models.*]` table (`extraction`, `gardener`, `synthesis`, `judge`) defaults on its own to
`http://localhost:8080/v1`, `qwen2.5-7b-instruct` and 60 s. A user with one local server sets only
`[models.extraction]` (or only `AGENTMEM_MODELS__EXTRACTION__*`). Synthesis and the judge then
silently call a different server, model and timeout. F-18 asks for one table to be enough. Two
options: inherit from `[models.extraction]`, or add a shared `[models.default]` table.

## Decision
Inherit from `[models.extraction]`. It needs no new config key and matches what users already write.
- Done in `ModelsSettings` with a `model_validator(mode="before")` in `src/agentmem/config.py`. For
  each of `gardener`, `synthesis` and `judge`, the raw table is `_merge(extraction_raw, table_raw)`:
  keys the user set in that table win, everything else comes from `extraction`. `extra_body` is merged
  key by key in the same way.
- Inheritance works on the merged data from all layers (file, env, overrides), so an env variable for
  `extraction` reaches the other tables too, unless they set that key themselves.
- `frontier` does **not** inherit `model`; it must still name its own model (the existing validator).
  It does inherit `base_url`, `timeout_seconds`, `max_tokens` and `extra_body` if they are unset.
- The untrusted-file check (`_check_implicit_file`) still looks at the file's own tables. A
  non-loopback `base_url` in `extraction` is already flagged there. `_require_key_for_remote` runs on
  validated settings, so inherited remote URLs are checked too.
- A later `[models.default]` table can be added on top of this without breaking anyone.

## Consequences
- One table configures every task for a single local server. Users with several servers set each
  table as before.
- `api_key` and `api_key_env` are inherited as well. That is correct for one server. Users who point
  `judge` at another provider must set its key there (as they already must).
- `config_hash` changes for configs that relied on the old per-table defaults. That is fine: the
  effective configuration really changed.
