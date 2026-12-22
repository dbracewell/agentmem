# ADR-0014: Diagnose eval misses by matching the gold answer against stored claims

Status: accepted (2026-12-21, F-19)

## Context
F-19 needs to know, per item, whether a missed fact was lost in extraction, retrieval or
contradiction handling. Asking an LLM would add cost and noise; the store already has every claim,
chunk and status.

## Decision
- A rule-based check, no model call: normalize the gold answer and test claim statements
  (`subject predicate object`) and chunk texts for it, as a whole-word phrase or as all its content
  words. Gold answers with no content words or more than 8 give stage `unknown`.
- Stages in order: `found`, `contradiction`, `retrieval`, `extraction`, `not_in_source`, `unknown`
  (definitions in architecture §11.1). `stage` describes the claims; whether the answer used source
  passages is reported separately (`source_fallback`).
- Exposed through an optional adapter method `explain(gold_answer) -> dict`, found with `getattr`
  like `ingest_stats()`. The `MemorySystem` protocol does not change, and baselines are not
  affected. `[eval] diagnose` (default true) turns the store scan off.
- A failure inside `explain` is logged and gives `diagnosis: null`; it never fails an item or
  changes a score.

## Consequences
- Cheap enough to run on every item (in-memory store, no model). Large grouped corpora
  (GraphRAG-Bench) scan all chunks per question; `diagnose = false` skips it.
- Paraphrased gold answers ("every 30 seconds" vs a claim of `30`) can be misclassified as
  `extraction`; the content-word rule reduces this but does not remove it.
