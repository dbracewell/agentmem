# Using AgentMem from MCP clients

`agentmem serve` is an MCP server on stdio. The client starts it as a subprocess and talks to it over
stdin and stdout, so you register it as a command, not a URL. The same process also runs the file
watcher and the Gardener (see [usage.md](usage.md)).

## Before you register it

1. Install the project (`uv sync`) and create a config and database with `agentmem init`.
2. Use **absolute paths** in the client config. Clients do not start the server in your project
   directory, so a relative `./agentmem.toml` or `db_path` will not be found.
3. Pass the config with `--config`. A config file picked up implicitly from the working directory is
   treated as untrusted.

Check that the command works before you register it:

```bash
uv run --project /ABSOLUTE/PATH/TO/AgentMem agentmem --config /ABSOLUTE/PATH/TO/agentmem.toml serve
```

It then waits for MCP messages on stdin; stop it with Ctrl-C.

## Claude Code

Add it with the CLI:

```bash
claude mcp add agentmem -- uv run --project /ABSOLUTE/PATH/TO/AgentMem agentmem --config /ABSOLUTE/PATH/TO/agentmem.toml serve
```

Or put it in `.mcp.json` in your project (or `~/.claude.json` for all projects):

```json
{
  "mcpServers": {
    "agentmem": {
      "command": "uv",
      "args": [
        "run",
        "--project",
        "/ABSOLUTE/PATH/TO/AgentMem",
        "agentmem",
        "--config",
        "/ABSOLUTE/PATH/TO/agentmem.toml",
        "serve"
      ]
    }
  }
}
```

Run `/mcp` in Claude Code to see that the server is connected.

## Claude Desktop

Edit `claude_desktop_config.json` (macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`,
Windows: `%APPDATA%\Claude\claude_desktop_config.json`), then restart Claude Desktop:

```json
{
  "mcpServers": {
    "agentmem": {
      "command": "uv",
      "args": [
        "run",
        "--project",
        "/ABSOLUTE/PATH/TO/AgentMem",
        "agentmem",
        "--config",
        "/ABSOLUTE/PATH/TO/agentmem.toml",
        "serve"
      ]
    }
  }
}
```

Claude Desktop may not find `uv` on its `PATH`. If it fails to start the server, replace `"uv"` with the
full path from `which uv`.

If `agentmem` is installed on your `PATH`, you can use `"command": "agentmem"` and drop
`uv run --project ...` from `args`.

## Tools

| Tool | Input | Output |
|---|---|---|
| `search_memory` | `query: str`, `k: int = 10`, `as_of: str \| None` (ISO 8601) | `query_type`, `claims` (with `claim_id`, `subject`, `predicate`, `object`, `valid_from`, `valid_to`, `confidence`, `provenance` of `path`, `chunk_id`, `quote`), `entities`, `snippets` (`path`, `text`, `score`) |
| `add_observation` | `text: str`, `observed_at: str \| None`, `source: str = "agent"` | `observation_id`, `claims_added`, `claims_superseded`, `entities_created` |
| `inspect_timeline` | `subject: str`, `predicate: str \| None` | `subject`, `canonical_name`, `aliases`, `entries` (`claim_id`, `predicate`, `object`, `valid_from`, `valid_to`, `tx_from`, `status`, `superseded_by`) |

- `search_memory` answers current-state questions by default; pass `as_of` for the state at a past time.
- `add_observation` stores a fact the agent learned. A new value for a single-valued predicate
  supersedes the old claim and keeps it in the timeline.
- `inspect_timeline` shows the full history, including superseded claims.
- Inputs are validated, and text is capped at `max_observation_chars` (default 20 000).

## Trust and troubleshooting

- Observations from agents share the graph with ingested files. Check each claim's `provenance` paths
  (observations start with `observation:`) before you rely on a claim.
- Logs go to stderr; the client usually shows them in its MCP log. Add `-v` before `serve` for more.
- Without a model server at the configured `base_url`, new text is stored but not extracted into
  claims until one is available.
