# ADR-0005: Single-process daemon with background threads

Status: accepted (v1)

## Context
DuckDB allows one writing process. The MCP client (Claude Code/Desktop) spawns the stdio server
itself. Watcher, ingestion and Gardener must not block queries.

## Decision
- `agentmem serve` is the daemon: MCP stdio on the main event loop, watcher → ingest worker thread,
  Gardener thread. `agentmem watch` is the same without MCP.
- `DuckDBStore` serializes writes with an `RLock`; per-thread cursors for reads; Gardener works in
  bounded batches and releases the lock between them.
- Sync engine methods are called from MCP tools via `anyio.to_thread.run_sync`.
- Logs go to stderr only (stdout is the MCP channel).

## Consequences
- Simple deployment: one command, no services. Not multi-user (a non-goal).
- Running `agentmem ingest` while the daemon holds the DB fails with a clear message; users ingest
  through the daemon (watched sources or `add_observation`).
