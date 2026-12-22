# ADR-0012: Fall back to source passages in the answer step, filtered by version and Gardener state

Status: accepted (2026-12-21, F-19)

## Context
AgentMem answers from extracted claims, so a fact extraction drops is lost (drift `port-current`:
`DEFAULT_PORT = 9200` in `repo/serve.py`). The human accepted a vector-RAG-style fallback to source
text. Today the eval adapter already shows up to 5 RRF-ranked snippets (none with `as_of`), with no
path or date: the code chunk ranks low, and old and new versions of a file look the same. A naive
fallback would also bring back values the Gardener has superseded.

## Decision
1. **Modes** (`[ablation] source_fallback`, CLI `--source-fallback`, recorded in `manifest.flags`):
   - `off`: claims (and community summaries) only, one model call. The claims-only ablation.
   - `always`: claims plus passages, one call.
   - `auto` (default): first call with claims only. Passages are added and a second call made when
     there are no claims, or the best claim score (max cosine of the query with the embedded claim
     statements) is below `[query] fallback_min_claim_score` (0.6; in that case the first call is
     skipped), or the model replies `"answerable": false`. At most two calls per question.
   `source_fallback` on the result is true when the final answer was made with passages.
2. **Which passages** (`query/fallback.py`): candidates are the top chunks by plain vector similarity
   (no RRF boost from claim support) plus the provenance chunks of the retrieved claims. Then:
   (a) with `as_of`, drop chunks whose document is dated after it (`mtime`, the observation time);
   (b) keep only the newest document version per source path (`metadata.path`/`metadata.source` for
   observations, `path` for files), at or before `as_of`; (c) drop a chunk if it backs at least one
   claim and every claim it backs is `superseded` (or, with `as_of`, not valid then), since the
   Gardener has already judged its content historical; (d) keep the best
   `fallback_max_passages` (5) by similarity.
3. Passages are shown with chunk id, path and date. The prompt says claims win, and between passages
   of one path the later date holds. The answer cites `passage_ids`; only shown ids are kept, and
   the result carries `cited_passages` (path included) as provenance.
4. The flow lives in `MemoryEngine.answer()`; `search()` with a synthesis model and the eval adapter
   both use it. MCP `search_memory` (no synthesis, raw snippets) is unchanged.

## Consequences
- Claims-only accuracy stays measurable (`off`), and the summary counts fallback answers.
- `auto` stops showing snippets when a claim matches and the model says it can answer. An item that
  only passed thanks to those snippets could regress; `always` is the escape hatch, and the human
  compares the modes on drift.
- A question that falls back costs one extra model call and one small embedding call.
- The 0.6 threshold is a guess for `bge-small`; result lines record `best_claim_score` for tuning.
