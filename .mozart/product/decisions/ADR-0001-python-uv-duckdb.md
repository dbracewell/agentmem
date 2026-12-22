# ADR-0001: Python + uv, DuckDB as the default store behind a Store protocol

Status: accepted (v1)

## Context
The brief fixes Python, Pydantic v2 and FastMCP, and leaves storage open between PostgreSQL+pgvector
and DuckDB. The product is local-first, single-user, offline; tests must run with one command and no
external services.

## Decision
- Python ≥ 3.11, `uv` for env/lock, `src/agentmem` layout, `pytest` + `ruff`.
- DuckDB (embedded file) is the only v1 backend. Vectors in `FLOAT[dim]` columns, brute-force
  `array_cosine_similarity` (no extension download).
- All persistence goes through `agentmem.store.base.Store`; no SQL outside `src/agentmem/store/`.

## Consequences
- No database server to install; tests use `:memory:`.
- Single-writer process model (see ADR-0005).
- Postgres+pgvector can be added later as a second `Store` implementation; vector search will need an
  index (DuckDB `vss` or pgvector HNSW) once corpora exceed ~10^6 chunks.
