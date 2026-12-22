# ADR-0011: Whoever creates a model router or embedder closes it

Status: accepted (2026-12-21, F-18)

## Context
`MemoryEngine.close()` always closed the `ModelRouter` it was given. The eval adapter
(`AgentMemSystem`) shares one router across every engine it opens and closes the old engine on each
`reset()`. From the second item on, every model call went to a closed `httpx` client ("Cannot send a
request, as the client has been closed").

## Decision
- `MemoryEngine.open(..., router=..., own_router: bool = False)`. The engine closes the router in
  `close()` (and on a failed `open`) only when `own_router=True`. The same rule applies to the
  embedder: the engine only closes an embedder it created itself (the `_LazyEmbedder` path).
- `cli._open_engine` builds the router itself, so it passes `own_router=True`. The CLI keeps working as
  before.
- `AgentMemSystem` never passes `own_router`. `AgentMemSystem.close()` closes the last engine and then
  the router, once. `agentmem eval` (`cli._eval`) closes the system and the judge client in a `finally`
  block after `run_benchmark`.
- Future code that injects a resource follows the same rule: the creator closes it.

## Consequences
- An engine can be reopened many times on one router, which is what the eval adapter needs.
- A caller that injects a router and forgets to close it leaks an HTTP client until process exit. Tests
  that build routers use `with` blocks.
