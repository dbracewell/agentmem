# Self-Healing Local Knowledge & Graph-RAG Synthesizer

[![CI](https://github.com/dbracewell/agentmem/actions/workflows/ci.yml/badge.svg)](https://github.com/dbracewell/agentmem/actions/workflows/ci.yml)

> An autonomous, local-first memory daemon and temporal knowledge graph engine that continuously extracts claims, resolves contradictions, and prunes stale beliefs on consumer hardware.

---

## Overview

Standard Retrieval-Augmented Generation (RAG) pipelines and static knowledge graphs degrade over time. As new papers, technical notes, and codebases are ingested, duplicate entities accumulate, outdated assumptions coexist alongside current facts, and multi-hop retrieval accuracy steadily drops.

This project addresses knowledge rot through a **Self-Healing Local Knowledge & Graph-RAG Synthesizer**. Instead of treating ingestion as a one-time static indexing step, the system pairs fast local extraction with an asynchronous **"Gardener" consolidation loop**. Inspired by sleep-time compute and temporal graph architectures, the background worker merges duplicate nodes, resolves conflicting assertions via bitemporal edge versioning, and maintains compressed community summaries—all while running on local models and exposing a standardized **Model Context Protocol (MCP)** interface.

---

## Core Architectural Features

* **Bitemporal Graph + Vector Hybrid Storage:** Tracks both *transaction time* (when a fact was ingested) and *valid time* (`valid_from` / `valid_to`) alongside provenance links to source document chunks.
* **Streaming Local Extraction:** Watches local Markdown directories, PDFs, and code repositories, extracting typed `(subject, predicate, object, temporal_anchor)` claims using small local models with strict Pydantic schema validation.
* **Asynchronous "Gardener" Consolidation Loop:** A background daemon that wakes periodically to perform:
  * **Entity Resolution & Alias Merging:** Clusters semantically overlapping nodes and consolidates their edge histories.
  * **Contradiction Resolution:** Detects conflicting assertions sharing `(subject, predicate)`, invalidates superseded edges (`valid_to`), and links historical transitions (`SUPERSEDED_BY`) without destructive overwrites.
  * **Community Summarization & Selective Forgetting:** Updates high-level thematic summaries (e.g., via Leiden clustering) and decays unreferenced, low-confidence noise edges.
* **Tiered Inference Routing:** Uses lightweight local models (3B–9B) for continuous background extraction and graph maintenance, reserving larger models for complex on-demand multi-hop synthesis.
* **MCP Server Integration:** Exposes `search_memory`, `add_observation`, and `inspect_timeline` tools so any MCP-compatible agent or IDE can query and update the living knowledge base.

---

## Documentation

* [Usage guide](docs/usage.md): every command and flag, and the config file.
* [MCP client setup](docs/mcp-setup.md): register `agentmem serve` in Claude Code and Claude Desktop.
* [Ablation flags](docs/ablations.md)

---

## System Architecture

```text
[ Local Sources: Markdown / PDFs / Repos ]
                    │
                    ▼
┌───────────────────────────────────────────┐
│  1. Streaming Ingestion & Claim Extractor │  ◄── Small Local Model (GLiNER / llama.cpp)
└───────────────────┬───────────────────────┘
                    │ Typed Claims + Provenance
                    ▼
┌───────────────────────────────────────────┐
│  2. Hybrid Bitemporal Graph/Vector Store  │  ◄── PostgreSQL (pgvector) / DuckDB
│     • Documents (chunks + embeddings)     │
│     • Entities (canonical nodes + aliases)│
│     • Claims (valid_from, valid_to, src)  │
└──────┬──────────────────────────────▲─────┘
       │                              │
       ▼                              │ Updates / Merges / Invalidations
┌─────────────────────────────────────┴─────┐
│  3. Asynchronous "Gardener" Agent Loop    │  ◄── Sleep-Time Consolidation Worker
│     • Duplicate Node Clustering           │
│     • Contradiction & Timeline Resolution │
│     • Community Summaries & Decay         │
└───────────────────┬───────────────────────┘
                    │
                    ▼
┌───────────────────────────────────────────┐
│  4. Query Router & MCP Server Interface   │  ◄── FastMCP / Agent Clients
└───────────────────────────────────────────┘
```

---

## Development Roadmap

### Phase 1: Hybrid Temporal Storage Layer
* Implement the relational + vector schema (`documents`, `entities`, `claims`) in PostgreSQL (`pgvector`) or DuckDB.
* Build bitemporal query primitives supporting current-state lookups (`valid_to IS NULL`) and point-in-time historical traversals.

### Phase 2: Streaming Ingestion & Structured Extraction
* Build file watchers for local notes, papers, and code documentation.
* Implement structured claim extraction with Pydantic v2 validation and an initial lexical/vector entity-resolution gate.

### Phase 3: The Asynchronous "Gardener" Loop
* Build the background consolidation worker for fuzzy entity deduplication and alias merging.
* Implement the contradiction-resolution agent that compares newly ingested edges against active graph state, updating `valid_to` timestamps and `SUPERSEDED_BY` links.
* Add community detection summaries and confidence decay for stale noise edges.

### Phase 4: Query Router, MCP Server & Evaluation Harness
* Build the query classifier (routing single-hop factual, temporal, and global synthesis queries).
* Expose the memory engine via an MCP server.
* Wire up toggleable ablation flags (`--disable-gardener`, `--overwrite-only`, `--tiering-mode`) and automated benchmark runners.

---

## Evaluation & Research Plan

This repository is structured as both a usable local tool and a reproducible benchmark testbed for studying active memory consolidation, temporal reasoning, and selective forgetting.

### External Baselines
* **Standard Hybrid Vector RAG:** Dense embeddings + BM25 over fixed-size chunks (baseline floor for multi-hop and conflicting-fact retrieval).
* **Static Graph-RAG:** Microsoft GraphRAG and LightRAG (evaluating incremental update efficiency and avoidance of full re-indexing bottlenecks).
* **Temporal & Agentic Memory Systems:** Zep (Graphiti), Letta (MemGPT), and Cognee (comparing local small-model curation against cloud-heavy graph ingestion and text-block memory).

### Internal Ablations
1. **No-Gardener (Append-Only Graph):** Measures accuracy degradation caused by duplicate node dilution and unresolved contradictions.
2. **Overwrite-in-Place vs. Bitemporal Versioning:** Isolates the necessity of preserving historical edge timelines (`valid_from`/`valid_to`).
3. **Model-Size Tiering:** Evaluates accuracy-vs-compute Pareto curves across all-small local models, tiered local/frontier setups, and frontier-only baselines.

### Benchmark Suites & Metrics
* **Benchmarks:** [LongMemEval](https://arxiv.org/abs/2410.10813) (knowledge updates & abstention), [LoCoMo](https://snap-research.github.io/locomo/) (long-horizon temporal & multi-hop reasoning), GraphRAG-Bench, and a custom *Repo & Paper Drift* corpus.
* **Core Metrics:**
  * **Answer F1 / LLM-as-a-Judge Accuracy** across single-hop, multi-hop, and temporal queries.
  * **Contradiction Resolution Accuracy** (returning current state for active queries while preserving historical state for past queries).
  * **Graph Compression Ratio** (node/edge reduction post-consolidation).
  * **Local Compute Footprint & P95 Query Latency** (VRAM usage, background consolidation throughput, and retrieval speed).

---

## Suggested Reading & References

* **Stateful Agent Memory & Sleep-Time Compute:** Letta / MemGPT architecture (*"MemGPT: Towards LLMs as Operating Systems"* & Letta Sleep-Time Agents).
* **Temporal Knowledge Graphs:** Zep's Graphiti architecture (*"Zep: A Temporal Knowledge Graph Architecture for Agent Memory"*).
* **Lightweight Graph-RAG:** LightRAG (*"LightRAG: Simple and Fast Retrieval-Augmented Generation"*).
* **Long-Horizon Memory Benchmarks:** LoCoMo (*"Evaluating Very Long-Term Conversational Memory of LLM Agents"*) and LongMemEval.
* **Agent Tool Integration:** [Model Context Protocol (MCP)](https://modelcontextprotocol.io) Python SDK (`FastMCP`).