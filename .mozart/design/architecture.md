# AgentMem — Technical Architecture

Status: v1, revised 2026-12-21 (second revision) for F-19 (recover facts that claim extraction
misses: miss diagnosis, source context for code files, source fallback in the answer step; §11,
ADR-0012..0014, epic E-12). Earlier revisions: F-18 (§10, ADR-0009..0011, E-11) and F-17 (§9,
ADR-0008, E-10), both now built; sprint 3 (F-16, CI first).
Owner: Tech Manager. Inputs: `README.md`, `.mozart/product/vision.md`, `.mozart/product/features.md`.
Decisions: `.mozart/product/decisions/ADR-0001..0014`.

State on the integration branch (2026-12-21): E-1..E-11 are built, including CI, the real-dataset
work of §9 (S-008..S-013) and the real-model-server work of §10 (S-001..S-007: `own_router`,
`extra_body`, model-table inheritance, reasoning replies, `ExtractionFailed`/`extraction_failed`,
`model_endpoints`, `structured_output`). Not built yet: everything in §11 (E-12). None of its new
names (`SourceContext`, `SourceFallback`, `SourcePassage`, `explain()`, `QuerySettings`,
`ablation.source_fallback`) exist in `src/` yet.

### Epic map (`.mozart/backlog/epics/`)

| Epic | Features | Risk | Package(s) owned | Open stories |
|---|---|---|---|---|
| E-1 Foundation and bitemporal store | F-1, F-2 | medium | `store/`, `embed/`, `config.py`, `models.py` | none (done) |
| E-2 Incremental ingestion | F-3 | low | `ingest/` | S-012, S-055 |
| E-3 Claim extraction + resolver gate | F-4 | medium | `llm/`, `extract/` | S-018 |
| E-4 Gardener: contradictions + merges | F-5, F-6 | high | `gardener/{contradictions,dedup,scheduler,jobs}.py` | S-020..S-023, S-054 |
| E-5 Retrieval, MCP server, daemon | F-11 | medium | `query/retrieval.py`, `mcp_server.py`, `docs/` | S-024..S-028 |
| E-6 Routing, tiers, communities | F-7, F-9, F-10 | low | `query/{router,synthesis}.py`, `gardener/communities.py` | S-031, S-032 |
| E-7 Decay + ablation flags | F-8, F-12 | medium | `gardener/decay.py`, run manifest in `config.py` | S-033..S-035 |
| E-8 Eval harness + baselines | F-13, F-14, F-15 | low | `eval/` | S-036, S-053, S-056 |
| E-9 CI + baseline tests + hardening | F-16 | high | `.github/`, `scripts/`, `tests/`, hardening touches | S-044..S-052 |
| E-10 Real benchmark data: verify + pin | F-17 | low | `eval/datasets/`, `tests/eval/realdata/`, `tests/fixtures/eval_*` | none (done) |
| E-11 Eval against a real model server | F-18 | medium | `llm/{base,openai_compat}.py`, `config.py` (`ModelSettings`, `ModelsSettings`), `engine.py` (open/close), `eval/baselines/agentmem_adapter.py`, `eval/harness.py`, `cli.py` (`_open_engine`, `_eval`), `docs/usage.md` | none (done) |
| E-12 Recover facts extraction misses | F-19 | medium | `eval/diagnosis.py` (new), `extract/{prompts,extractor,context}.py`, `ingest/{pipeline,project}.py`, `query/{fallback,synthesis}.py`, `engine.py` (answer path), `config.py` (`QuerySettings`, `SourceConfig.project`, `AblationSettings.source_fallback`), `eval/baselines/agentmem_adapter.py`, `eval/harness.py`, `cli.py` (flag), `docs/` | new (§11) |

Next-sprint priority: F-19 (E-12) is the only open feature (Should). Its first story (miss
diagnosis) goes first so the other two can be measured against it; see §11.5 for the order.

Sprint-3 planning rule (product owner, F-16): S-049, S-050 and S-051 open the sprint (S-049
alone, then S-050 with S-051 alongside, per ADR-0007), and every other sprint-3 story depends on S-050. If that does not fit in the velocity, Should/Could work and
E-9 hardening (S-044..S-048, S-052) move to sprint 4 first.

---

## 1. Stack

| Concern | Choice | Why |
|---|---|---|
| Language | Python ≥ 3.11 | Brief constraint; ML/MCP ecosystem. |
| Packaging / env | `uv` + `pyproject.toml` (hatchling build), `src/` layout | One-command setup (`uv sync`), lockfile, fast. |
| Schemas | Pydantic v2 | Brief constraint (F-4). Also used for config and MCP I/O. |
| Store | DuckDB (embedded, single file) behind a `Store` protocol | No server to run, offline, fast analytics, trivial in tests (`:memory:`). Postgres+pgvector can be added later behind the same protocol (ADR-0001). |
| Vectors | DuckDB `FLOAT[dim]` columns + `array_cosine_similarity`, brute force | No extension download (offline). Fine up to ~10^5–10^6 chunks; HNSW (`vss`) is a later optimisation. |
| Embeddings | `Embedder` protocol. Default prod: `fastembed` `BAAI/bge-small-en-v1.5` (384-d, ONNX, CPU) as extra `[embed]`. Tests: deterministic `HashingEmbedder`. | No torch needed; tests need no model. |
| LLMs | `LLMClient` protocol. Default impl: OpenAI-compatible HTTP via `httpx` (works with `llama-server` from llama.cpp and Ollama), JSON-schema constrained output. Tests: `ScriptedLLM` fake. | One client covers local runtimes and frontier endpoints (F-9) (ADR-0003). |
| PDF | `pypdf` | Pure Python, light. |
| File watching | `watchdog` + startup reconciliation scan | Cross-platform; scan makes it robust to missed events. |
| MCP | `mcp` package (`mcp.server.fastmcp.FastMCP`), stdio transport | Brief constraint (F-11). |
| Graph algorithms | `networkx` (connected components, Louvain/Leiden-like communities via `louvain_communities`) | Pure Python; `leidenalg`/`igraph` optional extra later. |
| CLI | stdlib `argparse` | Zero deps. |
| Tests | `pytest` (+ `pytest-timeout`, `pytest-cov` in CI) | `uv run pytest -q`. No network, no models in default run. |
| Lint / format | `ruff check` (rules `E,F,I,UP,B,S`) + `ruff format` | One fast tool (ADR-0006). |
| Type check | `mypy` (+ `pydantic.mypy` plugin), lenient globally, strict for new modules | Most common choice, and the Pydantic plugin works with it (ADR-0006). |
| CI | GitHub Actions, `astral-sh/setup-uv`, `uv sync --frozen`, one `ci-ok` gate job | Same lockfile as local runs, no secrets (ADR-0006). The gate for every merge (`require_ci`, ADR-0007). |

Core runtime deps (keep to these; adding one needs a note in the story): `pydantic>=2`, `duckdb>=1.1`,
`httpx`, `pypdf`, `watchdog`, `mcp>=1.2,<2` (2.x drops `mcp.server.fastmcp`), `networkx`, `numpy`.
Extras: `embed` = `fastembed`; `dev` = `pytest`, `pytest-timeout`, `pytest-cov`, `ruff`, `mypy`.
Heavy/optional (not in v1 stories unless asked): `gliner`, `llama-cpp-python`, `leidenalg`.

---

## 2. Components

```
            ┌────────────── agentmem.cli / agentmem.mcp_server ──────────────┐
            │                           │                                    │
            ▼                           ▼                                    ▼
      ingest.watcher ──► ingest.pipeline ──► extract.* ──► MemoryEngine ◄── query.*
                                                            │    ▲
                                                            ▼    │
                                                   store.DuckDBStore  ◄── gardener.*
```

`MemoryEngine` (`src/agentmem/engine.py`) is the **single facade** that CLI, MCP server, Gardener
scheduler and the eval harness use. No component outside `store/` writes SQL.

| Component | Path | Responsibility | Feature |
|---|---|---|---|
| Config | `config.py` | `Settings` (Pydantic) loaded from `agentmem.toml` + env (`AGENTMEM_*`) + CLI flags; ablation flags; `RunManifest` (config hash, flags, model ids, seed, git sha) written per run. | F-9, F-12 |
| Clock | `clock.py` | `Clock` protocol (`now() -> datetime UTC`); `SystemClock`, `FixedClock` for tests. All tx-times come from here. | F-1/F-2 |
| Domain models | `models.py` | Pydantic models: `Document`, `Chunk`, `Entity`, `Claim`, `ClaimLink`, `Provenance`, `MergeRecord`, `Community`, query result types. | all |
| Store | `store/` | `Store` protocol (`base.py`), `DuckDBStore` (`duckdb_store.py`), SQL migrations (`migrations/NNNN_*.sql`, runner `migrate.py`), bitemporal SQL (`temporal.py`). Thread-safe via one connection + `RLock`. | F-1, F-2 |
| Embedding | `embed/` | `Embedder` protocol (`base.py`: `dim`, `model_id`, `embed(texts) -> np.ndarray`), `hashing.py`, `fastembed_embedder.py`, `factory.py`. | F-1 |
| LLM | `llm/` | `LLMClient` protocol (`complete_json(prompt, schema, *, max_tokens) -> dict`, `complete(prompt)`), `openai_compat.py` (reads reasoning-model replies, `finish_reason`, sends `extra_body`, token budget floor: ADR-0009), `fake.py` (`ScriptedLLM`), `routing.py` (`ModelRouter`: task class → client per tiering mode). | F-4, F-9, F-18 |
| Ingestion | `ingest/` | `loaders.py` (markdown, pdf, code/text → `LoadedFile`), `chunking.py` (heading-aware MD, page-aware PDF, blank-line/def-aware code, size cap + overlap), `hashing.py` (sha256 of normalized text), `pipeline.py` (`IngestPipeline.ingest_file/delete_file`), `watcher.py` (`SourceWatcher`: watchdog → debounce queue → pipeline; `reconcile()` scan). | F-3 |
| Extraction | `extract/` | `schema.py` (Pydantic `ExtractedClaim`, `ExtractionResult`), `prompts.py` (takes an optional `SourceContext`: path, project, kind; ADR-0013), `context.py` (`SourceContext`, built per document), `extractor.py` (`ClaimExtractor`: LLM call, validate, retry ≤ N, log rejects), `temporal_anchor.py` (parse ISO/“2024”, “March 2023”… → `(datetime, precision)`), `predicates.py` (`PredicateRegistry`: normalize, synonyms, cardinality), `resolver.py` (`EntityResolver` gate: exact/alias → lexical (normalized + trigram Jaccard) → vector cosine ≥ threshold → else create). | F-4 |
| Gardener | `gardener/` | `scheduler.py` (`Gardener` thread: interval/idle trigger, runs jobs in small batches, stop event), `contradictions.py` (`resolve(keys)`; used both inline fast-path and by sweep), `dedup.py` (candidate blocking by embedding + lexical, merge, undo), `communities.py` (F-7), `decay.py` (F-8), `jobs.py` (job registry + `gardener_runs` logging). | F-5, F-6, F-7, F-8 |
| Query | `query/` | `retrieval.py` (hybrid: vector over chunks + entity match + claim lookup, fused with RRF), `router.py` (`QueryRouter`: rules first, optional LLM classifier → `factual|temporal|global`, fallback `hybrid`), `synthesis.py` (optional answer synthesis via `synthesis` tier; claims first, source passages on fallback), `fallback.py` (`SourceFallback`: when and which source passages the answer step sees; ADR-0012). | F-10, F-9, F-19 |
| Engine | `engine.py` | `MemoryEngine`: `open(settings)`, `ingest_path`, `delete_path`, `add_observation`, `search`, `timeline`, `current_state`, `as_of`, `run_gardener_once`, `close`. Applies ablation flags. | all |
| MCP server | `mcp_server.py` | `build_server(engine) -> FastMCP` with tools `search_memory`, `add_observation`, `inspect_timeline`; `main()` runs stdio. Sync engine calls via `anyio.to_thread.run_sync`. | F-11 |
| CLI | `cli.py` | `agentmem` entry point (see §4.2). | all |
| Eval | `eval/` | `harness.py` (run benchmark × config → `results/*.jsonl` + `summary.json` + manifest), `metrics.py` (token F1, EM, judge accuracy, contradiction accuracy, compression ratio, latency P95, throughput, VRAM probe), `datasets/` (`longmemeval.py`, `locomo.py`, `graphrag_bench.py`, `drift.py`: each yields `BenchItem`s), `judge.py`, `diagnosis.py` (where a missed gold answer was lost; ADR-0014), `baselines/` (`base.py` `MemorySystem` adapter protocol, `agentmem_adapter.py`, `vector_rag.py`). | F-13, F-14, F-15, F-19 |

---

## 3. Data model (DuckDB, migration `0001_init.sql`)

All timestamps are `TIMESTAMPTZ` in UTC, microsecond resolution. IDs are `TEXT` (ULID-like
`<prefix>_<26 chars>` generated in Python, `ids.py`). `tx_from`/`tx_to` = transaction time
(when the system believed it); `valid_from`/`valid_to` = valid time (when it was true in the world).

```sql
meta(key TEXT PRIMARY KEY, value TEXT)                -- schema_version, embed_model_id, embed_dim
schema_migrations(version INTEGER PRIMARY KEY, applied_at TIMESTAMPTZ)

sources(source_id TEXT PK, root_path TEXT, kind TEXT /*markdown|pdf|code|observation*/, added_at)
documents(doc_id TEXT PK, source_id TEXT, path TEXT, content_hash TEXT, mtime TIMESTAMPTZ,
          tx_from TIMESTAMPTZ, tx_to TIMESTAMPTZ NULL, metadata JSON)
          -- one row per *version* of a file; current version: tx_to IS NULL
chunks(chunk_id TEXT PK, doc_id TEXT, ord INTEGER, text TEXT, text_hash TEXT,
       start_offset INTEGER, end_offset INTEGER, page INTEGER NULL, heading TEXT NULL,
       embedding FLOAT[dim], tx_from, tx_to NULL)
       -- unchanged chunks (same text_hash) are carried to the new doc version, not re-embedded/re-extracted

entities(entity_id TEXT PK, name TEXT, norm_name TEXT, type TEXT, embedding FLOAT[dim],
         canonical_id TEXT /* = entity_id unless merged; always flattened */,
         merged_into TEXT NULL, created_at, updated_at)
entity_aliases(entity_id TEXT, alias TEXT, norm_alias TEXT, source TEXT /*extracted|merge*/, added_at)

claims(version_id TEXT PK, claim_id TEXT /*logical id, stable across versions*/,
       subject_id TEXT, predicate TEXT, object_entity_id TEXT NULL, object_literal TEXT NULL,
       object_norm TEXT /* comparison key */,
       valid_from TIMESTAMPTZ, valid_from_precision TEXT /*instant|day|month|year|unknown*/,
       valid_to TIMESTAMPTZ NULL,
       tx_from TIMESTAMPTZ, tx_to TIMESTAMPTZ NULL,
       status TEXT /*active|superseded|archived|retracted*/,
       confidence DOUBLE, ref_count INTEGER, last_referenced_at TIMESTAMPTZ,
       needs_review BOOLEAN DEFAULT false, consolidated BOOLEAN DEFAULT false,
       cause TEXT NULL /* e.g. 'merge:<merge_id>', 'contradiction:<claim_id>' */)
claim_provenance(claim_id TEXT, chunk_id TEXT, doc_id TEXT, start_offset INTEGER NULL,
                 end_offset INTEGER NULL, quote TEXT NULL, extractor_model TEXT, added_at, live BOOLEAN)
claim_links(from_claim_id TEXT, to_claim_id TEXT, kind TEXT /*SUPERSEDED_BY|CORROBORATED_BY*/, tx_from)

merges(merge_id TEXT PK, winner_id TEXT, loser_ids JSON, reason TEXT, score DOUBLE,
       created_at, undone_at NULL)
communities(community_id TEXT PK, level INTEGER, member_ids JSON, summary TEXT, summary_model TEXT,
            member_hash TEXT, embedding FLOAT[dim], updated_at)
gardener_runs(run_id TEXT PK, job TEXT, started_at, finished_at, stats JSON, error TEXT NULL)
ingest_log(id TEXT PK, path TEXT, event TEXT, status TEXT, detail TEXT, at TIMESTAMPTZ)
runs(run_id TEXT PK, started_at, manifest JSON)       -- F-12: flags/config per run
```

### Bitemporal rules (ADR-0002)

- Claim **rows are immutable** except for closing `tx_to`. Any change (supersede, archive, retract,
  re-confidence) = set `tx_to = now` on the current row and insert a new row with the same `claim_id`.
- *Current state*: `tx_to IS NULL AND valid_to IS NULL AND status = 'active'`.
- *As-of valid time T* (current knowledge): `tx_to IS NULL AND valid_from <= T AND (valid_to IS NULL OR valid_to > T) AND status IN ('active','superseded')`.
- *As-known-at transaction time K*: replace `tx_to IS NULL` with `tx_from <= K AND (tx_to IS NULL OR tx_to > K)`. Both T and K can be combined.
- `valid_from` = parsed `temporal_anchor`; if absent, the document's `mtime` (observations: time
  supplied by agent, else `now`). Precision is stored and used for tie-breaking, not for filtering.
- Entities are read through `canonical_id`: every claim query joins
  `entities e ON e.entity_id = claims.subject_id` and groups on `e.canonical_id`. This is how merges
  "re-point" claims without rewriting them; undo just restores `canonical_id` (ADR-0002).
- Timeline for `(subject, predicate)`: all versions with `tx_to IS NULL` for the canonical subject
  (all aliases merged in), ordered by `valid_from`, with `SUPERSEDED_BY` links attached.
- Deleting a source file: the document version gets `tx_to`; its provenance rows go `live=false`;
  claims with no live provenance left get a new version with `status='retracted'` (they stay visible
  to as-known-at queries before the deletion).

### Contradiction rules (ADR-0004)

Key = `(canonical subject, predicate)`. Only predicates with cardinality `single` conflict
(`PredicateRegistry`, `src/agentmem/extract/predicates.toml`; unknown predicates default to `multi`).
For a new claim N vs the active claim A on the same key:
1. Same `object_norm` → corroboration: no new version; add provenance, `ref_count+1`, confidence up,
   `CORROBORATED_BY` link.
2. `N.valid_from > A.valid_from` → A gets new version with `valid_to = N.valid_from`,
   `status='superseded'`; link `A SUPERSEDED_BY N`.
3. `N.valid_from < A.valid_from` → N is historical: insert N with `valid_to = A.valid_from`,
   `status='superseded'`, link `N SUPERSEDED_BY A`.
4. Equal valid_from (or both `unknown` precision) → later `tx_from` wins; if
   `|confA − confN| < review_margin`, also set `needs_review = true` on both.
Run inline for the keys touched by each ingest/observation (fast path, rule-based, no LLM), and by the
Gardener sweep over `consolidated = false` claims and after merges. `--disable-gardener` turns both off
(append-only). `--overwrite-only` replaces A's row in place (UPDATE, no history) — ablation only.

---

## 4. Interfaces

### 4.1 Engine (Python) — `src/agentmem/engine.py`

```python
class MemoryEngine:
    @classmethod
    def open(cls, settings: Settings, *, clock: Clock | None = None,
             embedder: Embedder | None = None, router: ModelRouter | None = None,
             synthesis_llm: LLMClient | None = None,
             own_router: bool = False) -> "MemoryEngine"   # close() closes the router only if owned (ADR-0011)
    def ingest_path(self, path: Path) -> IngestReport          # file or dir, incremental
    def delete_path(self, path: Path) -> IngestReport
    def add_observation(self, text: str, *, source: str = "agent",
                        observed_at: datetime | None = None, metadata: dict | None = None) -> ObservationResult
    def search(self, query: str, *, k: int = 10, as_of: datetime | None = None,
               known_at: datetime | None = None, mode: str | None = None) -> SearchResult
    def current_state(self, subject: str, predicate: str | None = None) -> list[ClaimView]
    def as_of(self, subject: str, t: datetime, predicate: str | None = None,
              known_at: datetime | None = None) -> list[ClaimView]
    def timeline(self, subject: str, predicate: str | None = None) -> Timeline
    def run_gardener_once(self, jobs: Sequence[str] | None = None) -> GardenerReport
    def stats(self) -> GraphStats                               # nodes/edges for compression ratio
    def close(self) -> None
```

### 4.2 CLI — `agentmem` (`src/agentmem/cli.py`, `[project.scripts] agentmem = "agentmem.cli:main"`)

Global flags: `--config PATH` (default `./agentmem.toml`), `--db PATH`, `--disable-gardener`,
`--overwrite-only`, `--tiering-mode {all-small,tiered,frontier-only}`,
`--source-fallback {auto,always,off}` (F-19, ADR-0012), `-v`.

| Command | Does |
|---|---|
| `agentmem init` | Create DB, run migrations, write default `agentmem.toml`. |
| `agentmem ingest PATH...` | One-shot incremental ingest. |
| `agentmem watch` | Reconcile + watch configured `sources`; runs Gardener unless disabled. |
| `agentmem serve` | MCP stdio server (+ watcher + Gardener in background threads). |
| `agentmem garden [--job NAME] [--once]` | Run Gardener jobs. |
| `agentmem merges list` / `agentmem merges undo MERGE_ID` | Audit / undo (F-5). |
| `agentmem query "TEXT" [--as-of ISO] [--known-at ISO] [--debug]` | Search; `--debug` prints router class. |
| `agentmem timeline SUBJECT [PREDICATE]` | Print bitemporal history. |
| `agentmem eval BENCH --config CFG [--limit N] [--out DIR]` | Run benchmark (F-13). |

Exit code 0 on success, 2 on usage errors, 1 on runtime errors. Logging via stdlib `logging`
(stderr; **never stdout in `serve`**, stdout is the MCP channel).

### 4.3 MCP tools — `src/agentmem/mcp_server.py`

| Tool | Input | Output |
|---|---|---|
| `search_memory` | `query: str, k: int = 10, as_of: str \| None` (ISO) | `{query_type, claims:[{claim_id, subject, predicate, object, valid_from, valid_to, confidence, provenance:[{path, chunk_id, quote}]}], entities:[...], snippets:[{path, text, score}]}` |
| `add_observation` | `text: str, observed_at: str \| None, source: str = "agent"` | `{observation_id, claims_added, claims_superseded, entities_created}` |
| `inspect_timeline` | `subject: str, predicate: str \| None` | `{subject, canonical_name, aliases, entries:[{claim_id, predicate, object, valid_from, valid_to, tx_from, status, superseded_by}]}` |

Inputs are validated by Pydantic; text inputs capped (`max_observation_chars`, default 20 000).

### 4.4 Protocols (module boundaries)

- `store/base.py: Store` — the only persistence API. Methods grouped: documents/chunks, entities/aliases,
  claims (insert, close_version, find_active(key), query_current/as_of/timeline), vector search
  (`search_chunks(vec, k, ...)`, `search_entities(vec, k)`), merges, communities, logs, runs. Exact
  signatures are fixed by the E-1 stories; later epics add methods, never change existing ones.
- `embed/base.py: Embedder`, `llm/base.py: LLMClient`, `eval/baselines/base.py: MemorySystem`
  (`reset()`, `ingest(items)`, `answer(question, as_of) -> str`).

### 4.5 Config file `agentmem.toml`

```toml
db_path = ".agentmem/memory.duckdb"
[[sources]]  path = "~/notes"; kind = "markdown"
[[sources]]  path = "~/src/lanternfish"; project = "Lanternfish"   # optional; else detected (ADR-0013)
[embedding]  provider = "fastembed"; model = "BAAI/bge-small-en-v1.5"   # or "hashing"
[models.extraction]  base_url = "http://localhost:8080/v1"; model = "qwen2.5-7b-instruct"
                     timeout_seconds = 60; max_tokens = 1024
                     extra_body = { chat_template_kwargs = { enable_thinking = false } }  # ADR-0009
# gardener / synthesis / judge inherit every key they do not set from [models.extraction] (ADR-0010).
# frontier inherits too, but must name its own `model`.
[models.synthesis]   max_tokens = 2048     # only override what differs
[resolver]  lexical_threshold = 0.85; vector_threshold = 0.88
[gardener]  interval_seconds = 300; idle_seconds = 30; batch_size = 200; dedup_threshold = 0.9
[decay]     enabled = false; half_life_days = 90; archive_below = 0.15
[ablation]  disable_gardener = false; overwrite_only = false; tiering_mode = "all-small"
            source_fallback = "auto"          # auto | always | off (F-19, ADR-0012)
[query]     fallback_min_claim_score = 0.6; fallback_max_passages = 5
[eval]      system = "agentmem"; diagnose = true                  # F-19, ADR-0014
```

---

## 5. Directory layout

```
.github/workflows/ci.yml    # E-9 (F-16): lint, typecheck, test matrix, build check
scripts/check_wheel.py      # E-9: asserts package data files are in the built wheel
pyproject.toml              # E-1 story 1 owns; later stories only add deps / scripts / tool config
uv.lock
agentmem.example.toml
src/agentmem/
  __init__.py  ids.py  clock.py  config.py  models.py  engine.py  cli.py  mcp_server.py  logging.py
  store/      base.py duckdb_store.py temporal.py migrate.py migrations/0001_init.sql
  embed/      base.py hashing.py fastembed_embedder.py factory.py
  llm/        base.py openai_compat.py fake.py routing.py
  ingest/     loaders.py chunking.py hashing.py pipeline.py watcher.py project.py(F-19)
  extract/    schema.py prompts.py extractor.py temporal_anchor.py predicates.py predicates.toml resolver.py
              context.py(F-19)
  gardener/   scheduler.py jobs.py contradictions.py dedup.py communities.py decay.py
  query/      retrieval.py router.py synthesis.py views.py fallback.py(F-19)
  eval/       harness.py metrics.py judge.py diagnosis.py(F-19) datasets/{longmemeval,locomo,graphrag_bench,drift}.py
              baselines/{base,agentmem_adapter,vector_rag}.py
tests/
  conftest.py               # fixtures: fixed_clock, hashing_embedder, scripted_llm, engine (in-memory DuckDB)
  fixtures/                 # tiny md / pdf / code samples, scripted LLM responses (JSON)
  store/ ingest/ extract/ gardener/ query/ mcp/ eval/ test_cli.py test_engine.py
eval/data/                  # downloaded benchmarks (gitignored); eval/corpora/drift/ (F-15)
docs/                       # usage.md, mcp-setup.md, ablations.md
```

Ownership: each epic's stories write in their own package directory + matching `tests/<pkg>/`.
Shared files (`models.py`, `store/base.py`, `duckdb_store.py`, `engine.py`, `config.py`, `cli.py`,
`pyproject.toml`) are edited additively; new migrations are new files (`0002_*.sql`), never edits to
an applied one.

---

## 6. Testing approach

- `uv run pytest -q` runs everything; must pass offline, with no model, no GPU, in < 60 s.
- Store tests use `DuckDBStore(":memory:")` + `FixedClock`; bitemporal tests drive the clock explicitly.
- Migration tests: apply twice (idempotent), apply on a DB at version N-1, verify `schema_migrations`.
- Extraction/Gardener/router tests use `ScriptedLLM` (returns queued JSON or raises) and
  `HashingEmbedder` (deterministic, token-hash bag → normalized vector, so lexical overlap ≈ cosine).
- Ingestion tests write files to `tmp_path`; watcher tests call `reconcile()` and the debounce queue
  directly rather than sleeping on OS events (one smoke test with a short timeout is fine).
- MCP tests call tool functions on `build_server(engine)` in-process (no subprocess) plus one
  stdio round-trip test using the `mcp` client over a subprocess, marked `integration` if slow.
- Golden end-to-end test (`tests/test_engine.py`): ingest two dated notes that contradict →
  current_state returns new value, as_of(before) returns old, timeline shows `SUPERSEDED_BY`.
- Markers: `model` (needs a real local model/endpoint) and `bench` (slow, needs downloaded datasets)
  are deselected by default via `addopts = "-m 'not model and not bench'"`. `realdata` (F-17,
  ADR-0008) is **not** deselected: these tests skip on their own when `eval/data/<file>` is missing,
  so they skip in CI and run locally when the files are present. They must stay fast (see §9).
- **Entry-point tests (F-16):** every `agentmem` subcommand has a test in `tests/test_cli.py`. The
  test calls `agentmem.cli.main([...])` in-process, using `capsys` and `tmp_path` with an in-memory or
  temporary DB, and checks the exit code (0, 1 or 2 per §4.2) and the output. A story that adds a
  command adds its test. Every MCP tool has a test in `tests/mcp/` (§6, MCP bullet) once F-11 lands.
- **Every module has unit tests** in `tests/<pkg>/test_<module>.py`. That covers public functions and
  documented error paths, not line-count targets.

### 6.1 Continuous integration (ADR-0006)

`.github/workflows/ci.yml` runs on every push and pull request, on `ubuntu-latest`, with no secrets.
Each job runs `uv sync --frozen --extra dev`.

| Job | Commands |
|---|---|
| `lint` | `uv run ruff check .`; `uv run ruff format --check .` |
| `typecheck` | `uv run mypy` (config in `[tool.mypy]`, `files = ["src/agentmem"]`) |
| `test` (py 3.11, 3.13) | `uv run pytest -q --cov=agentmem --cov-report=term-missing --cov-report=xml`; upload `coverage.xml` |
| `build` | `uv build`; `uv run python scripts/check_wheel.py dist/*.whl`; `uv run --isolated --no-project --with dist/*.whl agentmem --help`; the same environment runs `load_migrations()` |
| `ci-ok` | `needs: [lint, typecheck, test, build]`, `if: always()`; fails unless every needed job's result is `success`. **This is the only check that branch protection and Mozart's `require_ci` depend on** (ADR-0007). |

Workflow `name: CI`, file `.github/workflows/ci.yml`, `on: push` (all branches) and `pull_request`
(all branches, including PRs into `mozart/integration` and the promote PR into `main`).

Tests must stay offline: no `embed` extra, `HF_HUB_OFFLINE=1`, and the LLM tests use `ScriptedLLM` or
a mocked `httpx` transport. Coverage is reported only, with no threshold. Package data (`*.toml`,
`*.sql` under `src/agentmem/`) must be found by `importlib.resources` or a path relative to
`__file__`, never relative to the repo root, so it works from the installed wheel. README shows the
CI badge (`https://github.com/<owner>/<repo>/actions/workflows/ci.yml/badge.svg`; take the owner and
repo from `git remote get-url origin`).

### 6.2 CI rollout and merge gating (ADR-0007)

| Step | Story | Depends on | Done when |
|---|---|---|---|
| 1. Format + fix drift | S-049 | nothing; runs alone | `ruff format --check .`, `ruff check .`, `mypy`, `pytest -q` all pass on the branch. Merged without CI (the workflow does not exist yet). |
| 2. Workflow | S-050 | S-049 | `ci-ok` is green on its own PR. The run URL is in the story notes. |
| 3. Test backfill | S-051 | S-049 (parallel with S-050) | Tests exist for the existing modules and for the existing CLI commands (`init`, `ingest`, `--help`, `--version`, `-v`, bad flag → 2). |
| 4. Everything else | all other sprint-3 stories | S-050 | `ci-ok` green on each PR. |
| 5. Live on `main` | sprint exit (Scrum Master + human) | promote PR | `ci-ok` green on the promote PR, and the push run on `main` green. Both URLs are in the sprint report. |

After step 2, the human enables branch protection requiring `ci-ok` on `main` and
`mozart/integration`. Before every push, engineers run `uv run ruff format .`, `uv run ruff check .`,
`uv run mypy` and `uv run pytest -q`. Branches started before S-049 merged must be rebased and
reformatted.

---

## 7. Concurrency & runtime (ADR-0005)

One process owns the DuckDB file (`serve` or `watch`). Inside it: MCP event loop (main thread),
watcher thread → ingest worker thread (queue), Gardener thread. `DuckDBStore` serializes writes with an
`RLock`; reads use per-thread cursors. Gardener works in batches of `batch_size` and yields between
batches so ingestion and queries are never blocked for long. A second CLI process against a busy DB
gets a clear error ("database is in use by `agentmem serve`").

---

## 8. Technical risks

| Risk | Mitigation |
|---|---|
| Small models emit invalid/hallucinated claims | Constrained JSON schema output, Pydantic validation, retry ≤ 2, rejects logged in `ingest_log`; quotes/offsets required for provenance; confidence from model + corroboration. |
| False merges (F-5) corrupt the graph | Conservative threshold + type must match + blocking; merges are non-destructive (`canonical_id`) and undoable; audit log. |
| False contradictions on multi-valued predicates | Cardinality registry, default `multi`; `needs_review` flag for close calls. |
| Brute-force vector search too slow at scale | Store behind protocol; DuckDB `vss` HNSW or pgvector backend later; measure in F-13 latency P95. |
| DuckDB single-writer limits | Single daemon process by design (ADR-0005). |
| Embedding model change invalidates vectors | `meta.embed_model_id/dim` checked on open; mismatch → error telling user to run re-embed (later story). |
| MCP stdout pollution breaks protocol | Logging to stderr only; test asserts nothing else on stdout. |
| Agent-supplied observations (untrusted text) | Treated as data in prompts (delimited), size-capped, provenance `source=agent`, never executed. |
| Benchmarks' licensing / size | Datasets downloaded by script to gitignored `eval/data/`; not committed. |
| Loaders do not match the real dataset layout (F-17) | Verified against the local real files (§9). Fixtures are updated to the real format, so CI covers the real layout. |
| `json.load` on the 2.7 GB LongMemEval `m` file uses all memory | Stdlib streaming reader `iter_json_array`, plus a `tracemalloc` bound test (ADR-0008). |
| An upstream dataset changes or is tampered with | SHA-256 pins checked before `os.replace`. A mismatch fails loudly and keeps the old file. |
| Real-data tests break the offline CI or slow down the local run | `realdata` tests skip when the files are missing. Slow checks (hashing or fully parsing `s`/`m`) are `bench` (opt-in). |
| Repo-wide `ruff format` / type fixes conflict with parallel stories | Formatting is its own story (S-049). It runs **first and alone** at the start of sprint 3 (ADR-0007), and CI keeps everything formatted after that. Type fixes are minimal and done in the same story. |
| `require_ci: true` with no workflow yet (bootstrap) | S-049 is the only PR merged without checks (Mozart's grace behaviour, or merged by hand). S-050's PR runs the new workflow on itself. |
| "Green locally" ≠ "green on GitHub" (F-16 was missed in sprint 2) | Done = `ci-ok` green on the PR, plus a green push run on `main` after promotion, with run URLs recorded (§6.2). |
| Job renames break required checks | Branch protection and Mozart depend only on the `ci-ok` aggregate job. |
| Package data missing from the wheel | CI `build` job: `scripts/check_wheel.py` + installed-wheel smoke test. |
| LLM-judge needs a cloud model | Judge is a configurable `LLMClient`; local judge default, cloud optional and recorded in manifest. |
| Reasoning models spend the whole token budget thinking (F-18) | `extra_body` turns thinking off; `finish_reason: length` gives a clear `LLMTokenLimitError`; call-site limits never lower the configured `max_tokens` (ADR-0009). |
| Local servers send reply shapes the client does not expect | One `_read_reply` function, tested against each shape seen (`reasoning_content`, no `content` key, `<think>` blocks). |
| One `[models.*]` table configured, others silently on defaults | Inheritance from `[models.extraction]` (ADR-0010) and an endpoint banner at the start of `agentmem eval`. |
| Engine closes a shared router | The creator closes what it created (ADR-0011); multi-item adapter test. |
| An eval run where every extraction failed looks clean | `extraction_failed` in `summary.json` and in the CLI output; an item whose every piece failed is an error. |
| Facts that live only in source text (code constants) are lost (F-19) | Path + project context in the extraction prompt (ADR-0013); source fallback in the answer step (ADR-0012); per-item miss diagnosis to see which one is needed (ADR-0014). |
| Source fallback brings back a value the Gardener superseded | Passages are filtered: newest version per source path (≤ `as_of`), and a chunk whose claims are all superseded is dropped. Claims are shown first and the prompt says they win (ADR-0012). |
| `auto` fallback no longer shows snippets when a claim matches, so an item that passed only thanks to snippets regresses | The second pass runs whenever the model says the claims do not answer (not only on a low score). `always` restores passages on every call. The human compares `auto`, `always` and `off` on drift. |
| `fallback_min_claim_score` (0.6) is not calibrated for `bge-small` | Each result line records `best_claim_score`, so one drift/LoCoMo run gives the data to tune it. The model-reported "not answerable" trigger does not depend on it. |
| A project name read from a README heading is untrusted text in the prompt | Cleaned, capped at 100 characters, JSON-quoted and placed in the delimited context block, never in the instructions (ADR-0013). |
| Diagnosis's gold-answer matching is a heuristic | Stage `unknown` when the gold answer is long or has no content words; the matching rule is documented and unit-tested (ADR-0014). Diagnosis never changes scores. |

---

## 9. Real benchmark data: verification and pinning (F-17, ADR-0008, epic E-10)

The human has downloaded the real files into `eval/data/` (git-ignored). Agents work offline and
**never** commit or copy dataset content into the repo.

| Benchmark | Local files (under `eval/data/`) | Size | Loader |
|---|---|---|---|
| LongMemEval | `longmemeval/longmemeval_oracle.json`, `longmemeval_s_cleaned.json`, `longmemeval_m_cleaned.json` | 15 MB / 277 MB / 2.7 GB | `eval/datasets/longmemeval.py` |
| LoCoMo | `locomo/locomo10.json` | 2.8 MB | `eval/datasets/locomo.py` |
| GraphRAG-Bench | `graphrag_bench/Corpus/{medical,novel}.json`, `graphrag_bench/Questions/{medical,novel}_questions.json` | 1–5 MB each | `eval/datasets/graphrag_bench.py` |

Every file is a top-level JSON array.

### 9.1 Code changes (only `src/agentmem/eval/datasets/`)

- `_common.py`: new `iter_json_array(path, how_to_download) -> Iterator[Any]`. It reads blocks with
  `json.JSONDecoder.raw_decode`, holds one element in memory at a time, and raises `DatasetError` with
  the path and offset on bad input. `read_records()` stays.
- `longmemeval.py`: `load()` uses `iter_json_array`, so `islice(limit)` stops reading early. Any
  differences found in field names or `question_type` values are fixed in `_item` and `_QUERY_TYPES`.
  An unknown `question_type` raises a `DatasetError` that names the value. `SHA256` is filled for
  `oracle`, `s` and `m`.
- `locomo.py`, `graphrag_bench.py`: verified against the real files and fixed. Each reads through
  `iter_json_array` (or keeps `read_records` for these small files, as long as the layout fix does not
  need streaming). `locomo.SHA256` and `graphrag_bench.SHA256` (keys `Corpus/medical.json`,
  `Corpus/novel.json`, `Questions/medical_questions.json`, `Questions/novel_questions.json`) are filled.
  Supported GraphRAG-Bench subsets: `medical` and `novel`.
- Download URLs stay the same (revision ids are not available offline). `download()` and `_fetch()`
  already check the pin before `os.replace`. Add tests for that path with a mocked `httpx` transport.
- No changes to `harness.py`, `cli.py` or the `MemorySystem` adapters, unless a loader fix changes the
  `BenchItem` contract. It should not: map the real fields onto the existing `BenchItem`/`BenchInput`.

### 9.2 Tests

| File | Marker | Checks |
|---|---|---|
| `tests/eval/test_json_stream.py` | none | `iter_json_array` unit tests: elements split across blocks, `]`/`,` inside strings, empty array, truncated file, non-array top level, early stop. |
| `tests/eval/conftest.py` | none | `real_data(relative)` fixture: returns `Path("eval/data")/relative` (found relative to the repo root, through `Path(__file__)`). Calls `pytest.skip("real dataset not present: …")` when the file is missing. |
| `tests/eval/realdata/test_longmemeval_real.py` | `realdata` | Full parse of oracle. `s` and `m` with `limit=3`. `m` with `limit=1` under `tracemalloc`, peak < 256 MiB. Every `question_type` seen is mapped. |
| `tests/eval/realdata/test_locomo_real.py` | `realdata` | Full parse. Item count > 0. Each item has inputs, a question and an answer. |
| `tests/eval/realdata/test_graphrag_bench_real.py` | `realdata` | Both subsets parse. Every question type is mapped. |
| `tests/eval/realdata/test_pins_real.py` | `realdata` (small files), `bench` (`s`, `m`) | Local file hashes match the pins. |
| `tests/eval/test_dataset_pins.py` | none | No pin is empty or malformed (64 lowercase hex characters). A wrong digest from a mocked transport → `DatasetError`, no target file written, `.part` removed. |
| `tests/eval/realdata/test_eval_cli_real.py` | `realdata` | For each benchmark: `agentmem eval <bench> --data <real path> --limit 2 --out tmp_path` with `ScriptedLLM` and `HashingEmbedder` exits 0 and writes `results/*.jsonl` and `summary.json`. |

Fixtures in `tests/fixtures/eval_memory/` and `tests/fixtures/eval_corpus/` are changed to match the
real layout. They are hand-written, with no text copied from the datasets. The existing offline loader
tests keep passing against them. Add `realdata` to `[tool.pytest.ini_options].markers`, and do **not**
add it to the `addopts` deselection.

Real-data tests must keep the local `uv run pytest -q` fast. Anything that reads or hashes all of `s`
or `m` gets the `bench` marker instead.

---

## 10. Eval against a real model server (F-18, ADR-0009..0011, epic E-11)

The first real `drift` run (14 items, local llama-server, reasoning model) gave `agentmem` 0 answered
and 14 errors. Causes, confirmed by the human: (a) the engine closed the shared router on `reset()`;
(b) the token budget ran out during thinking, and the server then sent a `message` with no `content`
key; (c) only `[models.extraction]` was set, so synthesis and the judge used the built-in defaults;
(d) call sites replaced the configured `max_tokens` with smaller fixed values. Agents test everything
offline with `ScriptedLLM` and a mocked `httpx` transport. The human checks the real run.

### 10.1 Changes by file

| File | Change | Story |
|---|---|---|
| `engine.py` | `open(..., own_router=False)`. `close()` and the failure path in `open()` close the router only when it is owned, and the embedder only when the engine created it (`_LazyEmbedder`). | 1 |
| `cli.py` `_open_engine` | Passes `own_router=True` (it built the router). | 1 |
| `eval/baselines/agentmem_adapter.py` | `close()` closes the last engine, then the router once. | 1 |
| `cli.py` `_eval` | `system.close()` (if it has one) and the judge's client `close()` in `finally`. | 1 |
| `config.py` `ModelsSettings` | `model_validator(mode="before")`: `gardener`, `synthesis`, `judge` and `frontier` get `_merge(extraction_raw, own_raw)`. `frontier` still needs its own `model` (ADR-0010). | 2 |
| `config.py` `ModelSettings` | `extra_body: dict[str, Any] = {}`. Rejects the reserved keys `model`, `messages`, `max_tokens`, `temperature`, `response_format`, `stream`; must be JSON-serialisable and ≤ 8 KiB. | 2 |
| `llm/base.py` | `LLMTokenLimitError(LLMError)`; `extract_json_object(text)` (strict, then without a code fence, then the last balanced `{…}`). `parse_json_object` is unchanged. | 3 |
| `llm/openai_compat.py` | `_read_reply(data) -> _Reply(text, finish_reason)` (ADR-0009 §1-2); body `max_tokens = max(call_site or 0, settings.max_tokens)`; `**settings.extra_body` merged into the body before the client's own keys, so they cannot be overridden; `complete_json` parses with `extract_json_object`. | 3 |
| `ingest/pipeline.py` | `ExtractionFailed(RuntimeError)`, raised by `ClaimExtractionStep` instead of a bare `RuntimeError`. Nothing else changes: the chunk stays pending and `add_observation` still raises. | 4 |
| `eval/baselines/agentmem_adapter.py` | `ingest()` catches `ExtractionFailed` per piece, counts it and goes on. If every piece of an item failed, it raises `ExtractionFailed` with the first message, so the item is an error. New `ingest_stats() -> dict[str, int]` (`extraction_chunks`, `extraction_failed`). | 4 |
| `eval/harness.py` | If the system has `ingest_stats()`, adds its values to `summary.json`. The `MemorySystem` protocol is unchanged (the method is optional, checked with `getattr`). Adds `model_endpoints` to `manifest.json`. | 4 |
| `config.py` | `model_endpoints(settings) -> dict[task, {host, model, timeout_seconds, max_tokens, extra_body_keys}]`, for tasks `extraction`, `gardener`, `synthesis`, `judge` (and `frontier` if set). Never includes keys or full URLs. | 4 |
| `cli.py` `_eval` | Prints `model_endpoints` to stderr before the run, one line per task; prints `extraction_failed` in the final line when it is not 0. | 4 |
| `docs/usage.md`, `agentmem.example.toml` | "Reasoning models and a single local server": one table is enough; `extra_body = { chat_template_kwargs = { enable_thinking = false } }` for Qwen3 on llama-server; `timeout_seconds` (default 60) must cover `max_tokens` at the server's tokens per second; the `AGENTMEM_MODELS__EXTRACTION__EXTRA_BODY` JSON form. | 5 |
| `config.py`, `llm/openai_compat.py` | *(Optional)* `structured_output` setting and one retry with `json_object` (ADR-0009 §6). | 6 |

Order: 1 and 2 in parallel; 3 after 2 (it reads `extra_body`); 4 after 1 and 2 (it shares
`agentmem_adapter.py` and `cli._eval` with 1); 5 after 2 and 3; 6 last and only if it fits.

### 10.2 Reply shapes the client must handle (tests in `tests/llm/test_reasoning_replies.py`)

| Reply | Result |
|---|---|
| `content` = text, `reasoning_content` = thinking, `finish_reason: stop` | the text |
| `content` = `"<think>…</think>{\"a\":1}"` | `{"a": 1}` from `complete_json` |
| `content` = `null` or `""`, `reasoning_content` = text, `finish_reason: stop` | the `reasoning_content` text |
| `finish_reason: length`, `message` = `{role, reasoning_content}`, **no `content` key** (the confirmed shape) | `LLMTokenLimitError` naming `max_tokens` |
| `finish_reason: length`, `content` = truncated JSON | `complete_json`: `LLMTokenLimitError`; `complete`: the text plus a warning |
| `content` = JSON inside a ```` ```json ```` fence or after some prose | the object (`extract_json_object`) |
| no `choices`; `choices[0]` without `message`; body not JSON | `LLMError` saying which part was missing, with no body text and no key |

Other required tests: `max_tokens = 8192` configured and a call site asking for 512 sends 8192; a call
site asking for more than the configured value sends its own value; `extra_body` appears in the request
body and cannot override `model`; reserved `extra_body` keys fail config validation.

### 10.3 Other tests

- `tests/test_engine_resources.py`: an injected router is still open after `engine.close()`; an owned
  one is closed; a failed `open()` closes only an owned router.
- `tests/eval/test_agentmem_adapter.py`: three items with `reset()` between them, `ScriptedLLM`
  wrapped to fail on a call after `close()`; every item reaches the model, and `close()` closes the
  router exactly once.
- `tests/test_config_models.py`: only `[models.extraction]` sets `base_url`, `model` and
  `timeout_seconds = 120`, and `gardener`, `synthesis` and `judge` all end up with those values; a key
  set in `[models.judge]` wins; the same through `AGENTMEM_MODELS__EXTRACTION__*`; `frontier` without
  `model` still fails; `extra_body` is merged key by key.
- `tests/eval/`: a run where the scripted extraction model always fails reports
  `extraction_failed > 0` and per-item errors, not a clean summary; the manifest has
  `model_endpoints` with no secret values; `agentmem eval` prints the endpoint lines to stderr
  (checked with `capsys`).

The run-time check (human): `agentmem eval drift --system agentmem --limit 20` against the local server
finishes with `errors: 0` and a numeric `judge_accuracy`.

---

## 11. Recover facts that claim extraction misses (F-19, ADR-0012..0014, epic E-12)

After F-18 the drift run gave `vector_rag` 14/14 and `agentmem` 13/14. The miss, `port-current`
(gold `9200`), lives only in `repo/serve.py` (`DEFAULT_PORT = 9200`, earlier `8710`), a three-line
file that never says "Lanternfish" or "server". What the current code does with it:

- The eval adapter adds each `BenchInput` as an observation (`engine.add_observation`, document path
  `observation:<id>`, `metadata.source = "repo/serve.py"`). The extraction prompt sees only the
  chunk text, so the model has no project to tie the constant to.
- `AgentMemSystem.answer_with_citations` already passes up to 5 snippets to the synthesizer (none with
  `as_of`). They are ranked by RRF with claim-support chunks, which pushes the code chunk down, and
  they carry no path or date, so the model cannot tell `8710` from `9200` even when both are shown.

F-19 adds three independent pieces. Diagnosis tells which one fixed (or failed) an item.

### 11.1 Miss diagnosis (ADR-0014) — story 1

| File | Change |
|---|---|
| `store/base.py`, `store/duckdb_store.py` | Additive: `list_current_claims() -> list[Claim]` (current transaction versions, any status) and `iter_current_chunks() -> Iterator[Chunk]` (chunks of current documents, text only needed). |
| `engine.py` | `evidence(matches: Callable[[str], bool], *, as_of=None) -> Evidence(claims: list[ClaimView], chunk_ids: list[str])`: claims whose statement `"{subject} {predicate} {object}"` matches, and chunks whose text matches. Read only. |
| `eval/diagnosis.py` (new) | `gold_matcher(gold) -> Callable[[str], bool] \| None` (rules below); `diagnose(engine, gold, retrieved_claim_ids, as_of) -> Diagnosis` with `stage` ∈ `found`, `retrieval`, `contradiction`, `extraction`, `not_in_source`, `unknown`, plus `claims_with_answer`, `retrieved_with_answer`, `source_has_answer`. |
| `eval/baselines/agentmem_adapter.py` | Keeps the last answer's retrieved claim ids, fallback flag, best claim score and cited paths. New optional method `explain(gold_answer) -> dict[str, Any]` returning `{"diagnosis": {...}, "source_fallback": bool, "best_claim_score": float \| None, "cited_paths": [...]}` (story 3 fills the last three; story 1 returns `source_fallback: false`, `best_claim_score: null`, `cited_paths: []`). |
| `eval/harness.py` | After `system.answer`, if the system has `explain` (checked with `getattr`, the `MemorySystem` protocol stays unchanged), merges its keys into the result line. With `settings.eval.diagnose = false` the adapter leaves out `diagnosis` (the store scan) but still reports `source_fallback`, so the fallback count never depends on diagnosis. An exception in `explain` is logged and gives `"diagnosis": null`; it never turns the item into an error. `summary.json` gets `diagnosis_stages: {stage: count}` and `source_fallback_answers: int` when any line has them. |
| `config.py` | `EvalSettings.diagnose: bool = True`. |

Gold matching: casefold, replace non-word characters with spaces, collapse spaces. A text matches if
it contains the normalized gold as a whole-word phrase, or if it contains every content word of the
gold (words of ≥ 2 characters that are not in a short fixed stopword list such as "a", "the", "every",
"of"). A gold answer with no content words or more than 8 content words gives `None` → stage `unknown`.

Stage, in this order: `found` (a retrieved claim matches); `contradiction` (matching claims exist,
but none is current for the question: all `superseded`/`retracted`, or with `as_of` none valid then);
`retrieval` (a matching claim is current but was not retrieved); `extraction` (no claim matches, a
chunk does); `not_in_source` (nothing matches). The answer may still be right via a source passage;
`stage` describes the claims, `source_fallback` the answer.

### 11.2 Source context for extraction (ADR-0013) — story 2

| File | Change |
|---|---|
| `extract/context.py` (new) | `SourceContext(path: str, project: str \| None, kind: SourceKind)` (frozen dataclass). `clean()` applies `clean_text`, caps path at 200 and project at 100 characters. |
| `extract/prompts.py` | `extraction_prompt(text, *, problems=(), context=None)`. With a context, a block before the begin marker: `Source path: "<json>"`, `Project: "<json>"`, stated as data. For `kind=code` one more instruction: constants, defaults and settings in the code are facts about the project or its named component (for example `DEFAULT_PORT = 9200` in `serve.py` → subject "<project> server", predicate `default_port`, object `9200`); the quote is still copied from the code. |
| `extract/extractor.py` | `extract(chunk, context=None)` passes it to every attempt, including retries. |
| `ingest/project.py` (new) | `project_name(files: Mapping[str, str]) -> str \| None` over a path → text map: `pyproject.toml` `[project].name`, `package.json` `name`, `Cargo.toml` `[package].name`, else the first `# ` heading of `README.md`/`README`/`README.rst`'s title line. Pure, no I/O. `project_for_root(root: Path) -> str \| None` reads only those candidate files (≤ 64 KiB each) and calls it. |
| `ingest/pipeline.py` `ClaimExtractionStep` | Builds the context per document: path = `metadata["path"]` or `metadata["source"]` (observations) else the path relative to its source root; kind = `detect_kind(path)` (observations with no file-like path → no context, as today); project = `SourceConfig.project` → `metadata["project"]` → `project_for_root(source root)` (cached per `source_id`) → source root directory name. Needs the configured sources: pass `settings.sources` in from `engine.py`. |
| `config.py` | `SourceConfig.project: str \| None = None` (1–100 chars, stripped). |
| `eval/baselines/agentmem_adapter.py` `ingest()` | Before adding observations, groups inputs by the first segment of `source` (`repo/serve.py` → `repo`) and calls `project_name` on the newest version of each path in the group; passes `metadata={"path": source, "project": name}` to `add_observation`. Inputs without a path-like source get no metadata (LongMemEval, LoCoMo unchanged). |
| `extract/predicates.toml` | Adds `default_port` (single; synonyms `port`, `server_port`, `listen_port`, `listens_on_port`), so a new port supersedes the old one. |

### 11.3 Source fallback in the answer step (ADR-0012) — story 3

| File | Change |
|---|---|
| `models.py` | `SourcePassage(chunk_id, path, at: datetime \| None, text, score)`. `SearchResult` gains `source_fallback: bool = False`, `best_claim_score: float \| None = None`, `cited_passages: list[SourcePassage] = []`. `snippets` and the MCP output shape are unchanged. |
| `config.py` | `AblationSettings.source_fallback: Literal["auto","always","off"] = "auto"` (so it is in `manifest.flags` like the other ablations); `QuerySettings(fallback_min_claim_score: float = 0.6 (0..1), fallback_max_passages: int = 5 (1..20))`, `Settings.query`. |
| `query/fallback.py` (new) | `SourceFallback(store, embedder, settings)`. `best_claim_score(query_vec, claims) -> float \| None`: max cosine of the query with the embedded claim statements (one `embed` call for ≤ k texts). `passages(query, query_vec, claims, *, as_of, known_at) -> list[SourcePassage]`: the selection rules of ADR-0012 §2. |
| `query/synthesis.py` | `synthesize(query, result, *, passages=None)`. Schema adds `"answerable": bool` and `"passage_ids": [str]`. Passages are shown as `[chunk_id, path, date, text]` JSON lines (text clipped to 800 chars), with the rule "prefer claims; use a passage only if no claim answers; between passages of the same path, the later date holds". `Synthesis` gains `answerable: bool`, `cited_chunk_ids: list[str]` (only ids that were shown). |
| `engine.py` | New `answer(query, *, k=10, as_of=None, known_at=None, synthesizer=None) -> SearchResult`: `_search`, then the two-pass flow of ADR-0012 §1 with the engine's synthesizer or the one passed in; sets `answer`, `cited_claim_ids`, `cited_passages`, `source_fallback`, `best_claim_score`. `search()` with a synthesis model calls the same flow, so `agentmem query` gets it too. |
| `eval/baselines/agentmem_adapter.py` | `answer_with_citations` calls `engine.answer(question, k, as_of, synthesizer=…)` instead of `search` + its own snippet stripping (the `as_of` rule now lives in the passage filter). Records the fields `explain()` returns. |
| `cli.py` | `--source-fallback {auto,always,off}` sets `ablation.source_fallback`; `agentmem query --debug` prints `source_fallback` and `best_claim_score`. |
| `docs/ablations.md`, `docs/usage.md`, `agentmem.example.toml` | The flag, the three modes, the `[query]` keys and `[[sources]] project`. |

MCP `search_memory` is not changed: it has no synthesis and already returns snippets with paths.
The fallback applies to synthesized answers (`agentmem query`, `engine.answer`, eval).

### 11.4 Tests

| File | Checks |
|---|---|
| `tests/eval/test_diagnosis.py` | Matcher: phrase, content-word, stopwords, `unknown` for long/empty gold. Each stage from a small in-memory engine with `ScriptedLLM`: `found`, `retrieval`, `contradiction` (superseded claim), `extraction`, `not_in_source`. |
| `tests/eval/test_harness.py` (extend) | A fake system with `explain` → `diagnosis` in the line and `diagnosis_stages` in the summary; `explain` raising → item still answered, `diagnosis: null`; a system without `explain` → lines unchanged; `eval.diagnose = false` → no `diagnosis` key, `source_fallback` still present. |
| `tests/extract/test_prompts.py`, `tests/extract/test_extractor.py` (extend) | Path and project are in the prompt (and in the retry prompt); a project name with newlines or a fake end marker is cleaned and stays inside the context block; code kind adds the code instruction, markdown does not. |
| `tests/ingest/test_project.py` | `project_name` order (pyproject > package.json > Cargo > README heading), bad TOML/JSON ignored, size cap. |
| `tests/ingest/test_pipeline_context.py` | A file in a source with `project = "X"` and one without (directory name / README heading); an observation with `metadata.path` gets a context, one without does not. |
| `tests/eval/test_agentmem_adapter.py` (extend) | Drift-style inputs: the scripted extraction model receives `repo/serve.py` and `Lanternfish` in its prompt. |
| `tests/query/test_fallback.py` | Passage rules: newest per path, `as_of` cut, chunk with only superseded claims dropped, cap; `best_claim_score` with `HashingEmbedder`. |
| `tests/query/test_synthesis.py` (extend) | Passages shown with path and date; invented `passage_ids` dropped; `answerable` parsed (missing → treated as true). |
| `tests/test_engine_answer.py` | Modes: `off` never shows passages and makes one call; `always` one call with passages; `auto` with a well-matching claim and `answerable: true` → one call; low score → passages; `answerable: false` → second call with passages, `source_fallback = true`. |
| `tests/eval/test_drift_port.py` | Golden offline check: drift corpus, `ScriptedLLM` that extracts nothing from `serve.py`, synthesis scripted to answer from the passage → `port-current` answer contains `9200`, the passage cited is `repo/serve.py` of the newest version, and `8710`'s chunk is not shown. With `source_fallback = off` the answer is the no-answer reply and the summary counts 0 fallback answers. |
| `tests/cli/test_flags.py` (extend) | `--source-fallback off` reaches `settings.ablation` and `manifest.json` `flags`. |

### 11.5 Order

1. Story 1 (diagnosis) first: it is how the human will see why `port-current` fails before and
   after stories 2 and 3.
2. Story 2 (extraction context) can run in parallel with story 1. Both touch
   `agentmem_adapter.py`, but different methods (`ingest` vs `answer_with_citations`/`explain`).
3. Story 3 (fallback) after story 1: it fills the `explain()` fields and shares `harness.py`.
4. The human checks on the local server: `agentmem eval drift --system agentmem` answers `9200` for
   `port-current` with the other 13 still passing, and the same run with `--source-fallback off`
   written to a separate `--out` gives claims-only accuracy. Optionally LoCoMo `--limit 50` for both
   systems.
