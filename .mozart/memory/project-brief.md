# Project brief: AgentMem (Self-Healing Local Knowledge & Graph-RAG Synthesizer)

**What:** A local-first memory daemon and bitemporal knowledge graph. It extracts typed claims from local
notes, PDFs and repos. A background "Gardener" merges duplicate entities, resolves contradictions by
versioning (never overwriting), and summarizes and prunes the graph. It is exposed to agents over MCP.
It is also a reproducible research testbed for memory consolidation. Full detail: `README.md`,
`.mozart/product/vision.md`, `.mozart/product/features.md`.

**For whom:** Developers who run local agents or IDEs and want persistent memory over their own sources,
and researchers benchmarking agent memory.

**Must-have features**
- F-1 Hybrid bitemporal store: documents, entities and aliases, claims with valid and transaction time, and provenance.
- F-2 Bitemporal queries: current state, as-of-time, and per-(subject, predicate) timelines.
- F-3 Streaming ingestion: incremental file watching of Markdown, PDFs and code.
- F-4 Claim extraction: small local model, Pydantic v2 validated `(s, p, o, temporal_anchor)`, entity-resolution gate.
- F-5 Gardener entity resolution: asynchronous alias merging that keeps history.
- F-6 Gardener contradiction resolution: `valid_to` + `SUPERSEDED_BY`, no destructive overwrites.
- F-11 MCP server: `search_memory`, `add_observation`, `inspect_timeline`.
- F-16 CI: GitHub Actions on every push and PR runs ruff lint, type check, offline pytest and a `uv build` package check. No deployment yet. **Not delivered in sprint 2; must be live and green on GitHub in sprint 3, planned first.**
- F-18 `agentmem eval --system agentmem` runs end to end on a real local server: the engine must not close a router it was handed, and the LLM client must read reasoning-model replies (`reasoning_content`, `<think>`). Top priority next sprint.

Should: community summaries (F-7), confidence decay (F-8), tiered model routing (F-9), query router (F-10),
ablation flags (F-12), benchmark harness (F-13), verify and pin the real benchmark datasets in git-ignored
`eval/data/` offline (F-17), recover facts that claim extraction misses: per-item miss diagnosis, file
path and project name in code extraction, and a source-chunk fallback with an ablation flag to turn it off (F-19). Could: external baselines (F-14), drift corpus (F-15).

**Constraints**
- Python. Pydantic v2 for schemas. FastMCP (MCP Python SDK) for the server.
- Storage: PostgreSQL + pgvector or DuckDB (not decided yet; keep storage behind an interface).
- Local models (3B–9B via llama.cpp / GLiNER) for extraction and maintenance. Must run fully offline on consumer hardware.
- Ingestion and consolidation are incremental: never require a full re-index.
- Keep provenance on every claim. Record which config and ablation flags each run used.

**Non-goals**
- No cloud service, multi-tenant use or GUI.
- No dependency on frontier or cloud models for core operation.
- No destructive overwrites of facts (except an explicit `--overwrite-only` ablation).

## Technical summary

- Python ≥ 3.11, `uv`, `src/agentmem/`, pytest + ruff. Setup `uv sync --extra dev`; test `uv run pytest -q` (offline, no models).
- DuckDB embedded store behind `store.base.Store`; no SQL outside `src/agentmem/store/`. Brute-force vector search on `FLOAT[dim]`.
- Claims are immutable version rows (`claim_id` + `version_id`, valid + tx intervals); merges set `entities.canonical_id`, never rewrite claims (ADR-0002).
- Contradictions: rule-based, single-valued predicates only (`extract/predicates.toml`), inline fast path + Gardener sweep (ADR-0004).
- Models via OpenAI-compatible HTTP (llama-server/Ollama); tests use `ScriptedLLM` + `HashingEmbedder` (ADR-0003).
- One daemon process (`agentmem serve`: MCP stdio + watcher + Gardener threads); logs to stderr only (ADR-0005).
- `MemoryEngine` (`engine.py`) is the single facade for CLI, MCP, Gardener and eval. Design: `.mozart/design/architecture.md`.
- CI (F-16, E-9, ADR-0006): GitHub Actions with `uv sync --frozen`, `ruff check` (+`S`), `ruff format --check`, mypy (lenient, strict on new modules), pytest with coverage report on py3.11 and 3.13, and a wheel package-data check. Every CLI command and MCP tool has an entry-point test.
- F-18 (E-11, Must, top priority; ADR-0009..0011, architecture §10): eval against a real reasoning-model server. The engine closes only routers it owns (`own_router`); `[models.gardener|synthesis|judge|frontier]` inherit unset keys from `[models.extraction]`; `ModelSettings.extra_body` is sent with every request (turn thinking off); the client reads `reasoning_content`/`<think>`/`finish_reason` and raises `LLMTokenLimitError`; call-site `max_tokens` is a floor, never a cap; eval reports `extraction_failed` and prints each task's endpoint.
- Epics E-1..E-12 in `.mozart/backlog/epics/` (E-4 Gardener and E-9 CI/hardening are high risk). Epic map: architecture.md, top. E-10 and E-11 are built.
- F-19 (E-12, Should; ADR-0012..0014, architecture §11): recover facts extraction misses. (1) Eval adapter's optional `explain(gold)` diagnoses each miss (`found|retrieval|contradiction|extraction|not_in_source|unknown`) by matching the gold answer against stored claims/chunks, no model call. (2) Extraction prompt gets `SourceContext` (path, project: `[[sources]] project` → metadata → pyproject/package.json/Cargo/README heading → root dir name). (3) `MemoryEngine.answer()`: claims first, then dated path-labelled source passages (newest version per path, never chunks whose claims are all superseded) when the best claim score < 0.6 or the model says `answerable: false`; `--source-fallback auto|always|off` in the manifest flags.
- F-17 (E-10, ADR-0008, architecture §9): loaders are verified against the real local files in git-ignored `eval/data/` (offline, never committed). Stdlib streaming `iter_json_array` for the 2.7 GB LongMemEval `m`. SHA-256 pins are filled in the loader modules. The `realdata` marker skips when files are missing (CI skips; local runs them). Slow full-file checks are `bench`.
- Sprint 3 order (ADR-0007): S-049 format runs alone → S-050 workflow (S-051 tests alongside) → all other stories depend on S-050. Merges gate on the single `ci-ok` job (`require_ci: true`). Done = green on the PR plus a green push run on `main`, with URLs recorded.
