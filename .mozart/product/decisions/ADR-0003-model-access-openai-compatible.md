# ADR-0003: Local models via an OpenAI-compatible HTTP client; pluggable embedders; fakes in tests

Status: accepted (v1)

## Context
Extraction and Gardener tasks must run offline on 3B–9B models (llama.cpp / Ollama); synthesis may use
a larger local or frontier model (F-9). Tests must not need any model.

## Decision
- `LLMClient` protocol with one real implementation: OpenAI-compatible `/v1/chat/completions` over
  `httpx`, using JSON-schema constrained output (`response_format`) when the server supports it.
  This covers `llama-server`, Ollama and most frontier gateways.
- `ModelRouter` maps task class (`extraction`, `gardener`, `synthesis`, `router`, `judge`) to a client
  based on `tiering_mode`.
- `Embedder` protocol; default `fastembed` (`BAAI/bge-small-en-v1.5`, 384-d, CPU ONNX) as extra
  `[embed]`; `HashingEmbedder` for tests and as a zero-dependency fallback.
- Tests use `ScriptedLLM` and `HashingEmbedder` only. GLiNER and in-process llama.cpp are optional later.

## Consequences
- The user runs a local model server separately; `agentmem` itself has no torch/GGUF dependency.
- Provider-specific APIs (e.g. native Anthropic) need a separate client later if wanted.
- Model ids are recorded in claim provenance and run manifests.
