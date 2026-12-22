# Vision: Self-Healing Local Knowledge & Graph-RAG Synthesizer (AgentMem)

Source: `README.md`. The product owner pointed to it as the brief.

## Problem

Standard RAG pipelines and static knowledge graphs get worse over time. As new papers, notes and codebases
are ingested, duplicate entities pile up, outdated assumptions sit next to current facts, and multi-hop
retrieval accuracy drops. Ingestion is treated as a one-time indexing step, so nothing cleans the knowledge
up afterwards. Fixing it means re-indexing everything, which is expensive, or using cloud-heavy memory systems.

## Users

- **Developers and power users running local AI agents or IDEs** who want a persistent, accurate memory over
  their own Markdown notes, PDFs and code repositories, reached through MCP.
- **Researchers studying agent memory** who need a reproducible testbed for active consolidation, temporal
  reasoning and selective forgetting, with ablations and benchmark runners.

## Vision statement

A local-first memory daemon that keeps a temporal knowledge graph healthy without supervision. It extracts
typed claims from local sources as they change. A background "Gardener" merges duplicates, resolves
contradictions without deleting history, and summarizes and prunes the graph. Any MCP-compatible agent can
query and update this living knowledge base, all on consumer hardware with small local models.

## Non-goals

These are inferred from the README. The product owner should confirm them.

- No cloud-hosted or multi-tenant service. The product is local-first and runs on one user's machine.
- No dependency on frontier or cloud models for core operation. Larger models are optional and only used
  for on-demand synthesis.
- No destructive overwrites of facts. Superseded claims are versioned, not deleted (except by deliberate
  decay of low-confidence noise).
- No full re-indexing on update. Ingestion and consolidation are incremental.
- No end-user GUI. The interfaces are MCP tools and the command line.

## Success criteria

- **Answer quality:** Answer F1 and LLM-as-a-judge accuracy on single-hop, multi-hop and temporal queries
  (LongMemEval, LoCoMo, GraphRAG-Bench, custom Repo & Paper Drift corpus) beat the standard hybrid vector
  RAG baseline and are competitive with GraphRAG/LightRAG and Zep/Letta/Cognee.
- **Contradiction resolution accuracy:** returns the current state for "now" queries and the historical
  state for point-in-time queries.
- **Gardener value shown by ablation:** measurable accuracy loss with `--disable-gardener` and with
  `--overwrite-only` compared with the full system.
- **Graph compression ratio:** fewer nodes and edges after consolidation, without losing accuracy.
- **Local footprint:** runs on consumer hardware with 3B–9B models. VRAM use, background throughput and
  P95 query latency are reported.
