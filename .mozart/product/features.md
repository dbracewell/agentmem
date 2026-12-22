# Features

Derived from `README.md`. Priorities use MoSCoW. Priorities follow the README roadmap: Phases 1–4 build the
working memory system (Must). Since 2026-12-22 the project is research first, so the evaluation layer
(F-12, F-13, F-21) is also Must, and new hardening work needs a reason tied to the research. Items marked
*(inferred)* need the product owner's confirmation.

---

## F-1 Hybrid bitemporal graph/vector store — **Must**

A relational and vector schema with `documents` (chunks + embeddings), `entities` (canonical nodes +
aliases) and `claims` (subject, predicate, object, `valid_from`, `valid_to`, transaction time, provenance
link to source chunk).

**Acceptance criteria**
- The schema stores documents, entities with aliases, and claims with both transaction time and valid time.
- Every claim links to the source chunk(s) it came from.
- Vector similarity search over chunk embeddings (and entity embeddings, if used) works.
- Schema migrations can be repeated and are tested.

**Open questions**
- PostgreSQL + pgvector or DuckDB (the README lists both)? Or support both behind one interface? *(inferred: one default backend for v1)*
- Which embedding model is the default?

## F-2 Bitemporal query primitives — **Must**

Query functions for the current state and for point-in-time history.

**Acceptance criteria**
- A current-state lookup returns only active claims (`valid_to IS NULL`).
- An "as of" query returns the claims valid at a given time T.
- A query can also filter by transaction time ("what did the system believe at T").
- The timeline for a `(subject, predicate)` pair returns the ordered history, including `SUPERSEDED_BY` links.

**Open questions**
- How fine is the time resolution, and what timezone handling applies to `temporal_anchor` values taken from text?

## F-3 Streaming ingestion from local sources — **Must**

File watchers on configured Markdown directories, PDFs and code repositories that ingest incrementally.

**Acceptance criteria**
- New, changed and deleted files in watched paths are detected and processed without a full re-index.
- Markdown, PDF and source code/docs are chunked and embedded.
- Reprocessing an unchanged file does nothing (content hashing).
- Ingestion progress and errors are logged.

**Open questions**
- Which code languages and doc formats are supported first?
- How does deleting a source file affect claims extracted from it (invalidate them, or keep them with the provenance marked)?

## F-4 Structured claim extraction & entity-resolution gate — **Must**

Small local models (GLiNER / llama.cpp, 3B–9B) extract typed `(subject, predicate, object, temporal_anchor)`
claims, validated with Pydantic v2. A lexical/vector gate links mentions to existing entities.

**Acceptance criteria**
- Extraction output is checked against a strict Pydantic v2 schema. Invalid output is retried or rejected and logged.
- Each claim keeps its provenance (document, chunk, offsets where available).
- New mentions are matched to existing entities by lexical and vector similarity above a configurable threshold. Otherwise a new entity is created.
- Runs fully offline on a local model.

**Open questions**
- Is the predicate vocabulary fixed (an ontology) or open?
- Which local model or runtime is the default and supported (llama.cpp, Ollama, GLiNER)?

## F-5 Gardener: entity resolution & alias merging — **Must**

A background worker that wakes periodically, clusters semantically overlapping entity nodes, and merges them
together with their edge histories.

**Acceptance criteria**
- Runs asynchronously on a configurable schedule or idle trigger, without blocking ingestion or queries.
- Duplicate entities are merged into one canonical node, and the old names are kept as aliases.
- Claims on merged nodes are re-pointed, and their history and provenance are kept.
- Merges are logged and can be audited, and ideally undone.

**Open questions**
- Can merges be undone in v1, or only audited?

## F-6 Gardener: contradiction resolution — **Must**

Detects conflicting assertions that share `(subject, predicate)`, closes superseded claims by setting
`valid_to`, and links them with `SUPERSEDED_BY`, without destructive overwrites.

**Acceptance criteria**
- A new claim that conflicts with an active claim on the same `(subject, predicate)` is detected.
- The superseded claim gets a `valid_to` and a `SUPERSEDED_BY` edge to its replacement. Neither claim is deleted.
- Current-state queries return the new value, and point-in-time queries before the change return the old one.
- Predicates that can hold several values at once (e.g., "authored") do not trigger false contradictions.

**Open questions**
- How is cardinality (single-valued or multi-valued) decided per predicate?
- How are ties or uncertain conflicts handled (newest wins, highest confidence, or flag for review)?

## F-7 Gardener: community summarization — **Should**

Updates high-level thematic summaries of graph communities (e.g., Leiden clustering) for global synthesis queries.

**Acceptance criteria**
- Communities are detected and refreshed incrementally after graph changes.
- Each community has a stored summary that is regenerated when its members change significantly.
- Summaries can be retrieved for global and thematic queries (F-10).

## F-8 Selective forgetting / confidence decay — **Should**

Decays unreferenced, low-confidence noise edges over time.

**Acceptance criteria**
- Claims have a confidence score that decays when they are not referenced or corroborated.
- Claims below a configurable threshold are pruned or archived, and the action is logged.
- Decay can be switched off.

**Open questions**
- Prune (delete) or archive (hide from queries but keep)?

## F-9 Tiered inference routing — **Should**

Small local models handle continuous extraction and maintenance. A larger model (local or frontier) is used
only for complex on-demand multi-hop synthesis.

**Acceptance criteria**
- Each task class (extraction, Gardener, synthesis) has its own model configuration.
- The system works end to end with only small local models.
- `--tiering-mode` selects all-small, tiered, or frontier-only.

**Open questions**
- Which frontier providers, if any, are supported for the large tier?

## F-10 Query router — **Should**

Classifies incoming queries as single-hop factual, temporal, or global synthesis and sends each to the right
retrieval strategy.

**Acceptance criteria**
- Each query is classified into one of the three types, and the type is visible in debug output.
- Factual queries use entity/claim lookup and vector search, temporal queries use the F-2 primitives, and global queries use the F-7 summaries.
- If classification fails, the query falls back to hybrid retrieval.

## F-11 MCP server — **Must**

Exposes the memory engine over the Model Context Protocol (FastMCP) with `search_memory`, `add_observation`
and `inspect_timeline`.

**Acceptance criteria**
- `search_memory` returns relevant claims, entities and source snippets with provenance.
- `add_observation` adds an agent-supplied observation through the same extraction and consolidation path.
- `inspect_timeline` returns the bitemporal history for an entity or `(subject, predicate)` pair.
- Works with at least one MCP client (e.g., Claude Code or Claude Desktop) on stdio.

**Open questions**
- stdio only, or also HTTP/SSE transport?

## F-12 Ablation flags — **Must** (raised from Should 2026-12-22)

Toggleable configurations for research: `--disable-gardener`, `--overwrite-only`, `--tiering-mode`.

**Acceptance criteria**
- `--disable-gardener` gives an append-only graph.
- `--overwrite-only` replaces claims in place instead of versioning them.
- `--tiering-mode` switches the model-size configurations.
- Each run records which flags were active.

## F-13 Evaluation harness & benchmark runners — **Must** (raised from Should 2026-12-22; next sprint)

Automated runners for LongMemEval, LoCoMo and GraphRAG-Bench that report the core metrics.

**Acceptance criteria**
- One command runs a benchmark against a chosen configuration and writes results to a file.
- Reports Answer F1 / LLM-judge accuracy by query type, contradiction-resolution accuracy, graph compression ratio, VRAM, throughput and P95 latency.
- Runs can be reproduced (seeds, model versions and config are recorded).
- *(Added 2026-12-22, gaps found by reading the harness; needed before the F-21 pilot.)*
  - **LoCoMo is ingested once per conversation.** Today only GraphRAG-Bench is grouped
    (`eval/harness.py:39`), so every LoCoMo question extracts its whole conversation again.
  - **Query latency excludes ingestion.** For ungrouped benchmarks the timer starts before ingest
    (`eval/harness.py:291-299`), so the reported P95 is not query latency.
  - **The summary reports accuracy and F1 by query type**, and the graph compression ratio. Neither is in
    `summary.json` today. LoCoMo's own question categories are kept in the result lines.
  - **Questions can be selected by conversation or by a seeded sample.** `--limit N` only takes the first
    N questions in the file.
  - **An interrupted run can be resumed** without repeating finished questions.
  - **A compare command** takes two or more runs over the same questions and reports paired differences with
    confidence intervals. It refuses runs whose questions or judge differ. Errors and unreadable
    verdicts are shown and never silently dropped.
  - **An OpenAI model can be the judge** through `[models.judge]`, while every other model stays local.
    - The client always sends `max_tokens` and `temperature` (`llm/openai_compat.py:122-129`), and
      `extra_body` may not override them. Newer OpenAI models are expected to reject these (check the
      current OpenAI docs), so the request must be adjustable per model. Local servers keep working unchanged.
    - The API key comes from an environment variable and never appears in config, logs or results.
    - Rate-limited judge calls (HTTP 429) are retried with a wait. A judge failure is reported as an error,
      never as a wrong answer.
    - Only the question, reference answer and system answer are sent, as today (`eval/judge.py:57-61`).
    - The judge's exact model version and token use are recorded for each run.

**Open questions**
- ~~Which LLM judge is used, and is a cloud judge acceptable?~~ Answered 2026-12-22: yes, an OpenAI model,
  for grading only. The exact model is fixed in the F-21 protocol.

## F-14 External baseline comparisons — **Should** (raised from Could 2026-12-22; after the F-21 pilot)

Adapters to run hybrid vector RAG (dense + BM25), GraphRAG, LightRAG, Zep/Graphiti, Letta and Cognee on the same benchmarks.

**Acceptance criteria**
- At least the hybrid vector RAG baseline runs in the same harness.
- Results from other baselines can be added through a common adapter interface.
- After a "go" from the F-21 pilot, at least one external memory system runs in the same harness, with the
  same models and questions. A paper claiming to beat "other approaches" needs this.

**Open questions**
- Which external system comes first? *(proposed: Zep/Graphiti, because it is also a temporal knowledge
  graph and so the closest competitor)*

## F-15 "Repo & Paper Drift" custom corpus — **Could**

A custom benchmark corpus of repos and papers whose facts change over time, used to test knowledge updates.

**Acceptance criteria**
- The corpus has time-ordered source versions and question/answer pairs with timestamps.
- It runs through the F-13 harness.

**Open questions**
- What sources go into it, and what licensing applies?

## F-16 CI pipeline and baseline test coverage — **Must** (sprint 3, carried over from sprint 2; top priority)

> **Status note (2026-12-15):** Sprint 2 delivered the groundwork (mypy, coverage and ruff `S` rules in S-041;
> secret ignores and version floors in S-042; config hardening in S-043), but **no GitHub Actions workflow
> exists yet**. S-049 (ruff format), S-050 (CI workflow and wheel check) and S-051 (backfilled unit and CLI
> tests) were not done. These must be planned first in sprint 3, before other feature work, and the sprint
> is not complete until CI is live and green on `main`.
>
> **Planning rule (2026-12-15, product owner):** any sprint-3 plan must contain S-049, S-050 and S-051 in its
> first wave. To stay within velocity, push lower-priority stories (Should/Could work and hardening stories
> without a Must dependency) to sprint 4. A plan without these three stories must not be approved.

A GitHub Actions workflow runs lint, type checking, tests and a build check on every push and pull request,
and the existing logic has unit tests. AgentMem has no HTTP API, so "API routes" here means its public entry
points: the `agentmem` CLI commands and, once they exist, the MCP tools (F-11). Deployment and publishing are
out of scope for now.

**Acceptance criteria**
- `.github/workflows/` contains a CI workflow triggered on every push and every pull request (all branches).
- CI installs dependencies exactly from the lockfile (`uv sync --frozen`) on Python 3.11 at minimum. Testing on more versions is a nice-to-have.
- **Lint:** `ruff check` and `ruff format --check` pass. Ruff's security rules (`S`) are enabled, with test-only ignores (follow-up U-3).
- **Type check:** a type checker is configured in `pyproject.toml` and runs on `src/agentmem/` in CI with zero errors. Existing type errors are fixed, not suppressed wholesale.
- **Tests:** `uv run pytest` runs offline (no model downloads, no network, using `ScriptedLLM` and `HashingEmbedder`) and passes in CI. Coverage is reported.
- **Unit tests for existing logic:** every module that already exists (config, store, loaders, chunking, temporal parsing, predicates, extractor, LLM client, routing, eval contracts and metrics) has unit tests. Any gaps found are filled.
- **Entry-point tests:** every existing `agentmem` CLI command has a test that calls it (e.g., via the CLI runner) and checks the exit code and output. MCP tools get tests when F-11 lands.
- **Build check:** `uv build` produces an sdist and a wheel. CI checks that the wheel contains the package data files (`predicates.toml`, SQL migrations) and that the installed wheel imports and runs `agentmem --help`.
- Any failing step fails the workflow, and the README shows a CI status badge.
- No secrets are needed for CI to pass.
- **Done means live on GitHub:** the workflow file is merged to `main`, and at least one workflow run on GitHub (on a push to `main` and on a pull request) has completed green. A link to that run is recorded in the story. Passing locally is not enough.

**Open questions**
- mypy or pyright, and strict from the start or start lenient? *(default if unanswered: mypy, non-strict for now, with stricter settings on new modules)*
- Should there be a minimum coverage threshold that fails CI? *(default: report only, no gate yet)*
- Run CI on macOS as well as Linux?
- Should a passing CI run be required before Mozart merges (`git.require_ci: true` in `.mozart/project.yaml`)?

## F-17 Verify and pin the real benchmark datasets — **Should** (next sprint)

> **Added 2026-12-21 (product owner):** the human downloaded the real datasets into `eval/data/`
> (git-ignored), so agents can work offline with no web access. Present: `longmemeval/longmemeval_oracle.json`,
> `longmemeval_s_cleaned.json`, `longmemeval_m_cleaned.json`; `locomo/locomo10.json`;
> `graphrag_bench/Corpus/{medical,novel}.json` and `graphrag_bench/Questions/{medical,novel}_questions.json`.
> Covers follow-ups U-26, U-27, U-28/U-33/U-38, U-31 and U-57.

The LongMemEval, LoCoMo and GraphRAG-Bench loaders (F-13) were written from published formats and tested
only on synthetic fixtures. Check them against the real files, fix any mismatch, pin the files by checksum,
and make the large LongMemEval file loadable without reading it all into memory.

**Acceptance criteria**
- Each loader parses the real local files in `eval/data/` without errors. Any mismatch in layout, field
  names or `question_type` values is fixed in the loader, and the synthetic fixtures are updated to match
  the real format.
- `agentmem eval <bench> --data eval/data/... --limit N` runs end to end for each of the three benchmarks
  (with a scripted or local model) and writes a results file.
- The SHA-256 pins (U-57) are filled in from the real files for every file listed above. `download()` checks
  downloaded bytes against them before `os.replace` and fails on a mismatch (U-31).
- LongMemEval `m` (multi-GB) is streamed record by record. With `--limit N`, memory use does not grow with
  the file size (U-27).
- Tests against the real data are marked and **skip when `eval/data/` is absent**, so CI stays offline and
  green. Fixture-based unit tests still cover every loader in CI.
- No agent needs network access for this feature. No dataset files are committed to the repo.

**Open questions**
- Pinning download URLs to a fixed revision needs the commit or revision id of each upstream source
  (Hugging Face `longmemeval-cleaned`, `GraphRAG-Bench`, GitHub `snap-research/locomo`), and agents cannot
  look these up offline. Can the human supply them? *(default if unanswered: keep the current URLs; the
  SHA-256 check makes any upstream change fail loudly instead of passing silently)*
- Only the `medical` and `novel` GraphRAG-Bench subsets are present. Is that the full set we want to support?

## F-18 Make `agentmem eval --system agentmem` run end to end against a real model server — **Must** (next sprint; top priority)

> **Added 2026-12-21 (product owner):** the first real baseline on `drift` (14 items, local
> llama-server) gave `vector_rag` 100% but `agentmem` 0 answered / 14 errors. Item 1 failed with
> `the model server reply is not a chat completion`; items 2–14 failed with
> `RuntimeError: Cannot send a request, as the client has been closed.`

**Diagnosis (PM reading, to be confirmed by the engineer):**
- `AgentMemSystem` (`src/agentmem/eval/baselines/agentmem_adapter.py`) passes one shared
  `ModelRouter` to every `MemoryEngine` it opens. `reset()` closes the previous engine, and
  `MemoryEngine.close()` (`src/agentmem/engine.py:613`) always closes the router too, so from the second
  item on every model call goes to a closed HTTP client. The engine closes a router it does not own.
- The first item's error is separate: the reply from the server could not be read as
  `choices[0].message.content` (`src/agentmem/llm/openai_compat.py:123`). The human's terminal shows it
  happens in **extraction**: `WARNING agentmem.extract.extractor: chunk … rejected: model call failed:
  the model server reply is not a chat completion`. Extraction uses `complete_json`, which sends
  `response_format: {"type": "json_schema", …}`. This message means the 2xx body was not JSON, or had no
  `choices[0].message.content` key at all; a `null` content would give "has no text content" instead.
  So the likelier cause is the server's handling of `json_schema` structured output (an error object,
  a streamed/SSE body, or a message without `content`), rather than plain reasoning output.
- **Update 2026-12-21 (human's `curl` test):** the server handles `json_schema` fine for a short
  prompt: both replies were normal chat completions with `content` set and the model's thinking in a
  separate `reasoning_content` field (`usage.completion_tokens_details.reasoning_tokens` counted inside
  `completion_tokens`). So `json_schema` support is not the cause. New likeliest cause: **the token
  budget runs out during reasoning.** Every request sends `max_tokens` = 1024 by default
  (`src/agentmem/config.py:155`), and reasoning tokens count against it. A real extraction prompt makes
  the model think much longer than "say hi", so it can hit the limit before writing any answer; the
  server then replies with `finish_reason: "length"` and probably no `content` key, which is exactly
  "not a chat completion". To be confirmed with a deliberately tiny `max_tokens`.
- **Confirmed 2026-12-21 (human's `curl` with `"max_tokens": 10`):** the server replied
  `finish_reason: "length"` with a `message` that has **no `content` key at all**, only a cut-off
  `reasoning_content`; all 10 completion tokens were reasoning tokens. That is exactly the shape that
  makes `openai_compat.py:123` raise "not a chat completion". Cause of item 1's failure: the 1024-token
  default is used up by reasoning before the model writes its answer.
- **Found 2026-12-21 (human: "`timeout_seconds = 120` is not honoured"):** each `[models.*]` table
  stands alone. Setting only `[models.extraction]` leaves `gardener`, `synthesis` and `judge` on their
  defaults (`http://localhost:8080/v1`, `qwen2.5-7b-instruct`, 60 s; `src/agentmem/config.py:146-165`).
  The eval run still calls synthesis (`eval/harness.py:96`, `agentmem_adapter.py:78`) and the judge
  (`eval/judge.py:65`), so those calls use a different server, model and timeout than the one the
  human configured. Nothing warns about this. The extraction client itself does apply
  `timeout_seconds` (`llm/openai_compat.py:47-62`, `:132`).
- **Found 2026-12-21 (human: "with the environment variable it still failed"):** expected. The
  `AGENTMEM_MODELS__EXTRACTION__*` variables only change extraction, just as the TOML table did, so
  synthesis and the judge still go to the defaults. A second problem hides behind that: some call sites
  pass a fixed `max_tokens` that **overrides** the model's configured value. Synthesis sends 512
  (`query/synthesis.py:20`), the query router 32 (`query/router.py:92`) and community summaries 400
  (`gardener/communities.py:29`). With thinking on, these calls run out of tokens no matter what
  `max_tokens` the user sets. Extraction and the judge do use the configured value.

**Acceptance criteria**
- `MemoryEngine` closes a router (and embedder) only if it created it; a router passed in by the caller
  stays open after `engine.close()`. The eval adapter closes its router once, at the end of the run.
- A test runs the `agentmem` system over several items with `reset()` between them and a scripted model,
  and every item reaches the model with no "client has been closed" error.
- The OpenAI-compatible client handles the reply shapes local servers really send: `content` that is
  `null` or empty with the text in `reasoning_content`, and `<think>…</think>` blocks in `content` (stripped
  before parsing). When it still cannot read a reply, the error says which part was missing (no reply body
  or secrets in the message).
- *(Nice-to-have, decided 2026-12-21: the human's server supports `json_schema`; do it only if it fits
  the sprint.)* `complete_json` works against servers that do not support `response_format: json_schema`: if the server
  rejects it or returns an unreadable reply, the client retries once with `json_object` or with no
  `response_format` (relying on the prompt and `parse_json_object`), or a per-model setting turns
  structured output off. Covered by tests with a scripted server for each case.
- The client reads `finish_reason`. When it is `length` and there is no usable answer, the error says
  the token limit was reached (for example "the model hit max_tokens before answering; raise
  max_tokens for this model"), not "not a chat completion". A truncated JSON answer gets the same
  clear error, not a parse error.
- Reasoning models can be run with thinking off or limited. Each model section accepts extra request
  fields that are sent unchanged with every call (for example
  `extra_body = { chat_template_kwargs = { enable_thinking = false } }` for Qwen3), settable from
  `agentmem.toml` and `AGENTMEM_*` variables. Raising `max_tokens` alone did not fix the human's run
  (8192 and 80192 still failed), so this setting is required, not optional. The docs show how to set it
  for a reasoning model and explain that `timeout_seconds` (default 60) must cover the token budget.
  Covered by a scripted-server test that replays the confirmed shape: `finish_reason: "length"`, a `message` with `role` and `reasoning_content` but no `content` key.
- One model table is enough for a single local server. A `[models.*]` table the user did not set
  (`gardener`, `synthesis`, `judge`) takes its settings from `[models.extraction]` instead of the
  hard-coded `localhost:8080` defaults. A key set in a table overrides the inherited value (`frontier`
  still has to name its own model). At the start of `agentmem eval`, and in the run manifest, the tool
  shows each task's endpoint host, model and `timeout_seconds`. It never prints keys. Covered by a
  config test where only `[models.extraction]` sets `base_url`, `model` and `timeout_seconds = 120`,
  and every section ends up with those values.
- A call site's fixed token limit (synthesis 512, query router 32, community summary 400) never
  goes below the model's configured `max_tokens`: the client uses the larger of the two, so raising
  `max_tokens` for a reasoning model raises it for every call. Covered by a test where
  `max_tokens = 8192` and the synthesis request is sent with 8192.
- A chunk rejected because the model call failed is counted in the eval summary, so a run where every
  extraction failed cannot look like a clean run.
- `agentmem eval drift --system agentmem --limit 20` against the human's local server finishes with
  `errors: 0` and a numeric `judge_accuracy` (checked by the human; agents use a scripted server).

**Open questions**
- ~~What does the server return for a structured-output request?~~ Answered: a normal completion with
  `content` plus `reasoning_content`.
- ~~What does the server return when `max_tokens` runs out during reasoning?~~ Answered:
  `finish_reason: "length"` and no `content` key, only partial `reasoning_content`.
- ~~Does raising `max_tokens` make the drift run pass?~~ No: 8192 and 80192 still gave errors. The
  `json_schema` fallback dropped to a nice-to-have anyway (human's decision).
- ~~Does the run pass with all four tables pointed at port 9000 with thinking off on the server?~~
  Answered 2026-12-21: with reasoning turned off on the server (checked in a chat), **item 1 now gets
  an answer**; the other items still error. This confirms both diagnoses: item 1 failed because
  reasoning used up the token budget, and the remaining errors are the closed-router bug. Only the code
  fixes above are left. (Assumed: items 2–14 still show "client has been closed"; the engineer should
  check this when reproducing.)
- ~~What error does item 1 give at 8192?~~ No longer needed: item 1 passes with thinking off.
- Does the human's server honour `chat_template_kwargs: {"enable_thinking": false}` (or `/no_think`
  in the prompt)?
- Should unset tables inherit from `[models.extraction]` (proposed above) or from a new shared
  `[models.default]` table? Inheriting from extraction needs no new config key. A shared table is clearer when
  the tasks use different servers.
- Which server software is on port 9000 (llama-server, Ollama, an MLX server)? It decides which
  structured-output modes are available.

## F-19 Recover facts that claim extraction misses (code-file facts, source fallback) — **Should**

> **Added 2026-12-21 (product owner):** after F-18, the first real `drift` run (14 items, local server)
> gave `vector_rag` 14/14 judge accuracy and `agentmem` 13/14. The one miss is `port-current`
> ("What is the default port of the Lanternfish server?", gold `9200`): AgentMem answered "The evidence
> does not answer the question." The only place the port appears is a three-line code file
> (`eval/corpora/drift/sources.jsonl:3` and `:8`: `DEFAULT_PORT = 8710`, later `9200`) that never says
> "Lanternfish" or "server". `vector_rag` finds the chunk by similarity; AgentMem answers only from
> extracted claims, so a fact extraction drops, or cannot tie to the right entity, is lost.
> This is a `tests_update` item, the kind the Gardener should win. The human decided that a
> vector-RAG-style fallback to source text is acceptable.

Make AgentMem stop losing facts that live only in source text, especially code. First find out where a
missed fact was lost, then improve extraction from code files, then fall back to the source chunks the
claims came from when no claim matches well enough.

**Acceptance criteria**
- **Diagnosis:** an eval run can report, per item, whether a stored claim contains the gold answer, and
  for a miss whether it was lost in extraction (no such claim), retrieval (claim exists but was not
  retrieved), or contradiction handling (claim exists but is superseded). The report for `port-current`
  on the drift corpus says which of these happened.
- **Extraction from code:** when extracting from a code file, the prompt gets the file path and the
  repository or project name, so a constant like `DEFAULT_PORT = 9200` in `repo/serve.py` can become a
  claim about the project's server (for example, "Lanternfish server — default port — 9200"). Covered by a
  scripted-model test that checks the path and project name are in the extraction prompt.
- **Source fallback:** when no retrieved claim matches the query well enough, the answer step also uses
  the source chunks those claims were extracted from (or the top source chunks by vector search),
  instead of answering "the evidence does not answer". Answers drawn from source text still carry
  provenance (source path), and current-vs-historical handling still applies: a fallback answer must not
  return a value the Gardener has marked superseded when a current claim exists.
- **Ablation flag:** a flag turns the fallback off (claims-only answering), it is recorded in the run
  manifest like the other ablation flags (F-12), and the eval summary counts how many answers used the
  fallback.
- **Pass/fail:** `agentmem eval drift --system agentmem` answers `9200` for `port-current`, and the other
  13 drift items still pass (checked by the human on the local server; agents use a scripted model).
  With the fallback flag off, results are reported separately so claims-only accuracy can still be
  measured.

**Open questions**
- What counts as "matches well enough" to skip the fallback: a similarity threshold, no claim at all, or
  always adding source chunks next to claims? *(default if unanswered: fall back when no claim passes a
  configurable similarity threshold)*
- Where does the project name for code files come from: the repo directory name, a `pyproject.toml` or
  README, or a per-source setting in `agentmem.toml`? *(default: the source root directory name, overridable
  per source)*
- Should the fallback be on by default for MCP `search_memory` too, or only for synthesis and eval?
- Confirm on a larger run (for example LoCoMo `--limit 50`) whether the gap with `vector_rag` holds
  beyond the 14 drift items.

## F-20 Restore a green CI on `main` — **Must** (next sprint; top priority, planned first)

> **Added 2026-12-22 (product owner):** PR 193 was merged with a failing `test` job on Python 3.11 and
> 3.13, so `ci-ok` is red on `main`. The human asked that it be fixed in the next sprint.

The only failure is `tests/test_s023_docs_and_routing_tester.py:31`
(`test_trust_docs_name_all_four_rejected_implicit_settings[config-docstring]`). The test requires
the phrase "with or without" (an API key) in the trust text of the `src/agentmem/config.py` module docstring.
The docstring now says "whether or not an API key is configured". The `agentmem.example.toml` trust
header still has the expected phrase and passes. CI result: 1 failed, 2587 passed, 19 skipped.

**Acceptance criteria**
- The `config.py` module docstring uses the same "with or without an API key" wording as the
  `agentmem.example.toml` trust header. The test stays strict and is not loosened, because it is there
  to keep the two trust texts from drifting apart.
- `uv run pytest -q` passes locally with no failures.
- `ci-ok` is green on the fix's PR and on the push run to `main` afterwards. Both run URLs are recorded.
- This story is planned first in the sprint. Other stories branch from the fixed `main`, so they start green.

**Open questions**
- Should merging with a red `ci-ok` be blocked by branch protection (follow-up U-50, a human step)? That
  would stop this from happening again.

## F-21 Research comparison: does AgentMem beat the alternatives? — **Must** (next sprint, after F-20 and the F-13 fixes)

> **Added 2026-12-22 (product owner):** AgentMem is a research project first, to find out whether this
> approach works better than others. If it does, the human writes a paper and then uses AgentMem in
> other programs.

A staged experiment whose rules are written down before the results are seen. A negative result is a valid outcome.

**Acceptance criteria**
- **Protocol first:** a short protocol document, approved by the human before the pilot, fixes the
  hypotheses, datasets, systems, models, primary metric, judge and go/no-go rule.
- **Development and test data are separate:** prompts, thresholds and bug fixes are tuned only on the
  development part (drift, plus a few LoCoMo conversations). The remaining data is held out for the final
  comparison. LoCoMo is split by conversation, never by question.
- **Fair comparison:** all systems use the same answer model, embedder, judge, questions and a comparable
  context budget. Any remaining difference (for example retrieval depth, now 8 chunks for `vector_rag`
  and 10 for `agentmem`) is justified in the protocol.
- **Model size (2026-12-22):** the main claim is about a small local model (3B–9B), which does all local
  model work (extraction, Gardener and answering) in every system. The 27B model is a second data point: in
  the pilot it runs only `vector_rag` and full AgentMem, to show whether a weak result comes from the
  approach or from the small model. The small model is chosen on development data and named in the protocol.
  If `gemma-4-E2B-it` passes the check below, the claim is worded "small local models up to 9B" instead of
  "3B–9B" (approved by the human). The paper names the exact models tested and gives their effective and total
  parameter counts from the model card.
- **Small-model check before the pilot (2026-12-22):** the first candidate is `gemma-4-E2B-it`, which the human
  already has. It is run on development data only, and the report gives the share of chunks whose extraction
  failed, the F-19 miss diagnosis, and judge accuracy for `agentmem` and `vector_rag`. The protocol sets the
  pass mark before the check is run. If the model fails it, the next candidate is a larger small model
  (proposed: `gemma-4-E4B-it`, then a 7B–9B model). Every candidate tried is reported, including those that failed.
- **Judging cost (2026-12-22):** before the pilot, a trial grades at most 50 development answers with the OpenAI
  judge, and its measured token use gives a cost estimate for the pilot and for stage 2. The human sets the
  spending limit from that estimate. No pilot judging starts before the limit is set.
- **Judge (2026-12-22):** one OpenAI model, pinned to an exact version and the same for every run. It only
  grades; it never extracts, consolidates or answers.
- **Stage 1, pilot:** `vector_rag`, full AgentMem, and AgentMem with `--source-fallback off`,
  `--disable-gardener` and `--overwrite-only` run on the same development questions. The claims-only run
  shows how much of the score comes from the graph rather than from falling back to source text.
- **Go/no-go:** the human decides from the pilot report whether to continue, change the approach or stop.
- **Stage 2, full comparison (only after a "go"):** the held-out data, LongMemEval, and at least one
  external memory system (F-14).
- **Paired statistics:** systems are compared question by question, and each difference is reported with a
  confidence interval that accounts for questions sharing a conversation, overall and by query type.
- **Judge check:** the human grades a random sample of answers without seeing which system wrote them, and
  agreement with the LLM judge is reported.
- Costs are reported next to accuracy: ingest time, query latency and model calls.

**Open questions**
- What result counts as "better"? *(proposed: higher judge accuracy than `vector_rag` on update and temporal
  questions, with a confidence interval above zero, and no meaningful loss on the other questions)*
- ~~Which judge?~~ Answered 2026-12-22: an OpenAI model. Still open: which exact version, and the spending
  limit for judging (the human is not sure yet; decided after the 50-answer trial above).
- ~~Which model size is the claim about?~~ Answered 2026-12-22: small models, with 27B as a second data
  point. First candidate: `gemma-4-E2B-it`, confirmed only if it passes the small-model check.
- ~~Does the claim's size range need rewording?~~ Answered 2026-12-22: yes, if E2B passes the check (see
  "Model size" above).

---

## Cross-cutting open questions

- ~~**Primary audience for v1:** daily-use tool or research testbed?~~ Answered 2026-12-22: research first,
  then a paper if the results support it, then use in the human's other programs. F-12 and F-13 are now Must.
- **Milestone and deadline:** is there a target venue or date for the paper?
- **Hardware target:** what minimum consumer hardware (GPU/VRAM, Apple Silicon) must be supported?
- **Packaging:** pip package, Docker, or both? How does the daemon run (CLI command, system service)?
- **License** and whether the project is public or open source.
