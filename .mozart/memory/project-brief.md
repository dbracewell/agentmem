# Project brief: AgentMem (Self-Healing Local Knowledge & Graph-RAG Synthesizer)

**What:** A local-first memory daemon and bitemporal knowledge graph. It extracts typed claims from local
notes, PDFs and repos. A background "Gardener" merges duplicate entities, resolves contradictions by
versioning (never overwriting), and summarizes and prunes the graph. It is exposed to agents over MCP.
**Research first (2026-12-22):** the goal is to find out whether this approach beats others, then write a
paper if it does, then reuse it in the owner's other programs. Full detail: `README.md`,
`.mozart/product/vision.md`, `.mozart/product/features.md`.

**For whom:** Researchers benchmarking agent memory (first of all the owner); later, developers who want
persistent memory for local agents or IDEs.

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
- F-20 Green CI on `main`: PR 193 was merged with one failing test, because the `config.py` docstring must say "with or without" an API key, matching `agentmem.example.toml`. **Next sprint, planned first.**
- F-12 Ablation flags: every run can switch off the Gardener, versioning or source fallback, and records it.
- F-13 Benchmark harness: ingest LoCoMo once per conversation, true query latency, results by query type, paired run comparison.
- F-21 Research comparison: protocol first, tune on development data only, pilot, human go/no-go, then held-out runs. Main claim: small local models (3B–9B); 27B is a second data point. First small candidate: `gemma-4-E2B-it`, if it passes a check on development data (the claim then reads "up to 9B"). Judge: a pinned OpenAI model, grading only; the human sets the spending limit after a 50-answer trial.

Should: community summaries (F-7), confidence decay (F-8), tiered model routing (F-9), query router (F-10),
one external memory system after the pilot (F-14), verify and pin the real benchmark datasets in git-ignored
`eval/data/` offline (F-17), recover facts that claim extraction misses: per-item miss diagnosis, file
path and project name in code extraction, and a source-chunk fallback with an ablation flag to turn it off (F-19). Could: drift corpus (F-15).

**Constraints**
- Python. Pydantic v2 for schemas. FastMCP (MCP Python SDK) for the server.
- Storage: PostgreSQL + pgvector or DuckDB (not decided yet; keep storage behind an interface).
- Local models (3B–9B via llama.cpp / GLiNER) for extraction and maintenance. Must run fully offline on consumer hardware.
- Ingestion and consolidation are incremental: never require a full re-index.
- Keep provenance on every claim. Record which config and ablation flags each run used.

**Non-goals**
- No cloud service, multi-tenant use or GUI.
- No dependency on frontier or cloud models for core operation. (The eval judge may be a cloud model.)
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
- Epics E-1..E-16 in `.mozart/backlog/epics/` (E-4 Gardener, E-9 CI/hardening and E-14 benchmark runs are high risk). Epic map: architecture.md, top. E-1..E-13 are built. E-16 (external system) is blocked until the pilot's "go".
- F-13 gaps (E-14, Must, next; ADR-0016..0018, architecture §13.1-13.5): `BenchItem.group` drives ingest-once, selection and clustering. Result lines are the source of truth and `summary.json` is computed from them. Answering and judging are separate phases (`--no-judge`, `eval-judge`), with `--resume`. Cloud judge: `max_tokens_field`, `send_temperature`, 429 retries, and a required cumulative `judge_token_limit`. `eval-compare` uses paired differences with t intervals clustered by conversation. OpenAI's current request rules are still unverified.
- F-21 (E-15, Must; ADR-0019, architecture §13.6-13.9): both systems get the same chunks, `top_k` and evidence budget. A failed answer call is an error, not "I don't know." Held-out data needs `--held-out`. Protocol, splits and configs live in `eval/protocol/`; running the check, trial and pilot are human steps. Old drift scores are not comparable with new ones.
- F-20 (E-13, done in sprint 5; ADR-0015, architecture §12): merge `main` back into integration with a merge commit after every promotion; never promote on a red `ci-ok`.
- F-19 (E-12, Should; ADR-0012..0014, architecture §11): recover facts extraction misses. (1) Eval adapter's optional `explain(gold)` diagnoses each miss (`found|retrieval|contradiction|extraction|not_in_source|unknown`) by matching the gold answer against stored claims/chunks, no model call. (2) Extraction prompt gets `SourceContext` (path, project: `[[sources]] project` → metadata → pyproject/package.json/Cargo/README heading → root dir name). (3) `MemoryEngine.answer()`: claims first, then dated path-labelled source passages (newest version per path, never chunks whose claims are all superseded) when the best claim score < 0.6 or the model says `answerable: false`; `--source-fallback auto|always|off` in the manifest flags.
- F-17 (E-10, ADR-0008, architecture §9): loaders are verified against the real local files in git-ignored `eval/data/` (offline, never committed). Stdlib streaming `iter_json_array` for the 2.7 GB LongMemEval `m`. SHA-256 pins are filled in the loader modules. The `realdata` marker skips when files are missing (CI skips; local runs them). Slow full-file checks are `bench`.
- Sprint 3 order (ADR-0007): S-049 format runs alone → S-050 workflow (S-051 tests alongside) → all other stories depend on S-050. Merges gate on the single `ci-ok` job (`require_ci: true`). Done = green on the PR plus a green push run on `main`, with URLs recorded.
