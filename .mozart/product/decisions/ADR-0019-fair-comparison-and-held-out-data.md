# ADR-0019: Same chunks and context budget for every system, and a guard on held-out data

Status: proposed (F-21, 2026-12-22). Changes the eval adapter of ADR-0012/0013.

## Context
Reading the code for F-21 showed that `agentmem` and `vector_rag` do not get comparable input:

- `vector_rag` splits each session into chunks of at most 1500 characters and shows 8. The `agentmem`
  adapter stores a whole session (up to 20,000 characters) as one chunk, makes one extraction call for
  it, and shows at most the **first 800 characters** of it as a fallback passage.
- Pieces of one long input share a source path and date. `SourceFallback` keeps only the newest document
  per path, so it can show **only the last piece**.
- When the answer model fails, `AnswerSynthesizer` returns nothing and the adapter answers "I don't
  know.", which is graded as wrong. The same failure in `vector_rag` is recorded as an error.

These would make AgentMem look worse, or different, for reasons unrelated to the research question.

## Decision
1. **One chunker for all systems.** Both adapters split inputs with the same helper, which uses the
   product's own `chunk_file`.
2. **Pieces of one input are one version.** They carry the same `metadata["version"]`, and the fallback
   keeps every piece of the newest version.
3. **One evidence budget.** `[query] context_max_chars` caps the evidence text for both systems, and
   `[eval] top_k` sets the same retrieval depth. Product defaults do not change; the protocol's configs
   set both.
4. **A failed answer call is an error in every system.** `SearchResult.synthesis_failed` reports it and
   the adapter raises. `agentmem query` and MCP behave as before.
5. **Held-out questions need `--held-out`.** `eval/protocol/splits.toml` lists the development
   conversations. A run that would touch anything else in LoCoMo or LongMemEval is refused without the
   flag, and the manifest records it.

## Consequences
- The earlier `drift` results (13/14 and 14/14) are not comparable with new runs and must be repeated.
- More, smaller extraction calls per session. Small models handle these better, but ingest takes longer.
- The guard prevents accidents, not intent. The manifest makes any use of held-out data visible.
