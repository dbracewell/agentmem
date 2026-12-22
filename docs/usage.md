# Using AgentMem

AgentMem is one command, `agentmem`. Install the project with `uv sync --extra dev` and run it as
`uv run agentmem ...`, or call `agentmem ...` directly once it is on your `PATH`.

```text
agentmem [global flags] COMMAND [command flags]
```

Global flags go **before** the command.

## Global flags

| Flag | Meaning |
|---|---|
| `--config PATH` | Config file. Default: `./agentmem.toml`. |
| `--db PATH` | Database file. Overrides `db_path` in the config. |
| `--disable-gardener` | Run no Gardener jobs (ablation). |
| `--overwrite-only` | Ablation: resolve contradictions by overwriting the old claim row, keeping no history. |
| `--tiering-mode {all-small,tiered,frontier-only}` | Ablation: which models serve which tasks. Default: `all-small`. |
| `--source-fallback {auto,always,off}` | Ablation: let the answer step read source passages when claims are not enough (`auto`, default), always, or never (claims only). See [ablations.md](ablations.md). |
| `-v`, `--verbose` | Log more to stderr. Repeat for more. |
| `--version` | Print the version. |
| `-h`, `--help` | Show help; works on every command too. |

Exit codes: `0` success, `2` usage error, `1` runtime error. Logs go to stderr. In `serve`, stdout is
the MCP channel and carries nothing else.

## Quick start

```bash
agentmem init                      # create the database and a default agentmem.toml
agentmem ingest ~/notes            # ingest once
agentmem query "Where does Alice work?"
agentmem timeline Alice works_at
```

Extraction needs an OpenAI-compatible model server (llama-server or Ollama) at the `base_url` set under
`[models.extraction]`. Without one, chunks are stored and stay pending.

## Commands

### `agentmem init`

Creates the database, runs migrations and writes a default `agentmem.toml` if there is none. An
existing config or database is kept.

```bash
agentmem init
agentmem --config ~/agentmem/agentmem.toml --db ~/agentmem/memory.duckdb init
```

### `agentmem ingest PATH...`

One-shot, incremental ingest of files and directories. Files that have not changed are skipped.

```bash
agentmem ingest ~/notes ~/papers/draft.pdf
```

### `agentmem watch`

Ingests the configured `sources`, then follows changes to them. Runs the Gardener unless it is
disabled. Stop it with Ctrl-C. It needs at least one `[[sources]]` entry in the config.

```bash
agentmem watch
agentmem --disable-gardener watch
```

### `agentmem serve`

Runs the MCP server on stdio, with the watcher and the Gardener in background threads. This is what an
MCP client launches; see [mcp-setup.md](mcp-setup.md). Running it by hand waits for MCP messages on
stdin.

```bash
agentmem --config ~/agentmem/agentmem.toml serve
```

### `agentmem garden [--job NAME] [--once]`

Runs Gardener jobs once and exits (`--once` is the default and is accepted for clarity). `--job` can be
repeated. Job names: `contradiction_sweep`, `dedup`, `decay`, `communities`. Without `--job`, all
jobs run. With `--disable-gardener`, no jobs run.

```bash
agentmem garden
agentmem garden --job dedup --job contradiction_sweep --once
```

### `agentmem merges list` and `agentmem merges undo MERGE_ID`

Audit and undo entity merges made by the Gardener. Merges set a canonical id and never rewrite
claims, so an undo restores the merged entities.

```bash
agentmem merges list
agentmem merges undo MERGE_ID
```

### `agentmem query "TEXT" [--as-of ISO] [--known-at ISO] [--debug]`

Searches the memory and prints answer, snippets and claims.

| Flag | Meaning |
|---|---|
| `--as-of ISO` | Claims valid at this time (valid time). |
| `--known-at ISO` | Only what was recorded by this time (transaction time). |
| `--debug` | Print the query type and route, whether source passages were used (`source_fallback`) and the best claim score (`best_claim_score`). |

`ISO` is an ISO 8601 date or datetime; without a zone it is UTC.

With a synthesis model, the answer is built from claims first. Source passages (with path and
date, newest file version only) are added when no claim matches well or the model says it cannot
answer; the sources it cites are printed as `cited sources`. Control this with `--source-fallback`
and the `[query]` keys below.

```bash
agentmem query "Where does Alice work?"
agentmem query "Where does Alice work?" --as-of 2024-01-01
agentmem query "Where does Alice work?" --known-at 2024-06-01T00:00:00Z --debug
```

### `agentmem timeline SUBJECT [PREDICATE]`

Prints the bitemporal history of a subject, optionally limited to one predicate. Superseded claims are
shown with the claim that replaced them. Exit code `1` if the subject is not found.

```bash
agentmem timeline Alice
agentmem timeline Alice works_at
```

### `agentmem eval BENCH --config CFG [--limit N] [--out DIR]`

Runs a benchmark. `BENCH` is one of `longmemeval`, `locomo`, `graphrag-bench`, `drift`. Here `--config`
is the config for the run, as the global `--config`. Other flags: `--data PATH` (dataset file or
directory, default `eval/data`) and `--system {vector_rag,agentmem}` (default: `eval.system` in the
config). Results go to a new `eval/runs/BENCH-SYSTEM-TIME` directory unless `--out` is given. A
directory that already holds a run is refused without `--resume` (go on with the same run) or
`--overwrite` (replace it). See [ablations.md](ablations.md) for the ablation flags.

```bash
agentmem eval drift --config agentmem.toml --limit 20 --out eval/runs/drift-try
agentmem --disable-gardener eval drift --config agentmem.toml --system agentmem
```

Each run directory holds `manifest.json` (configuration and status), `results/BENCH.jsonl` (one line
per question, written as it is answered), `ingests.jsonl` and `summary.json` (computed from the
others). The research comparison and its commands are in
[`eval/protocol/PROTOCOL.md`](../eval/protocol/PROTOCOL.md).

#### Selecting questions

| Flag | Meaning |
|---|---|
| `--group ID` | Only this group, such as a LoCoMo conversation. Repeatable. An unknown id is an error that lists the known ones. |
| `--split {dev,held-out}` | One side of `eval/protocol/splits.toml` (`locomo` and `longmemeval` only). |
| `--sample N` | N questions chosen by a seeded hash of their ids, so the order of the file does not matter. |
| `--seed S` | Seed for `--sample`. Default: `seed` in the config. |
| `--limit N` | At most N questions, applied last. |

```bash
agentmem eval locomo --config agentmem.toml --group conv-26 --group conv-30
agentmem eval locomo --config agentmem.toml --split dev --sample 30 --seed 7
```

#### Held-out data

`eval/protocol/splits.toml`, read from the working directory, lists the development conversations.
Every other `locomo` and `longmemeval` question is held out: a run that would ask one is refused
(exit 2) unless `--held-out` is given, and the manifest records it. Without the file there is no
guard. Tune only on development data.

```bash
agentmem eval locomo --config agentmem.toml --split dev
agentmem eval longmemeval --config agentmem.toml --held-out
```

#### Resuming a run

`--resume --out DIR` keeps the answered questions of `DIR` and asks the others again, including
those that failed. Repeat the original command with these flags. It is refused if the benchmark,
system, selection, settings (other than the judge's), git commit or questions differ. A conversation
with open questions is ingested again.

```bash
agentmem eval locomo --config agentmem.toml --split dev --out eval/runs/dev --resume
```

#### Answering now, judging later

A run grades each answer as it is given. With `--no-judge` it only answers; grade later with
`eval-judge`.

```bash
agentmem eval drift --config agentmem.toml --no-judge --out eval/runs/drift-answers
```

### `agentmem eval-judge RUN...`

Grades the saved answers that have no verdict and rebuilds `summary.json`. It prints the tokens used
and the average per answer.

| Flag | Meaning |
|---|---|
| `--config CFG` | Config file; its `[models.judge]` grades. |
| `--sample N` | Grade N answers in total, drawn from all the runs given. |
| `--seed S` | Seed for `--sample`. Default: `seed` in the config. |
| `--rejudge` | Drop all old verdicts of these runs first. Needed when the judge has changed: one run never holds two judges' verdicts. |

```bash
agentmem eval-judge eval/runs/drift-answers --config agentmem.toml --sample 50 --seed 42
agentmem eval-judge eval/runs/drift-answers --config agentmem.toml
agentmem eval-judge eval/runs/drift-answers --config agentmem.toml --rejudge
```

#### Token limit and ledger of a remote judge

A judge on another machine (any non-loopback `base_url`) costs money, so it does not start without a
limit on the total tokens it may use:

```toml
[models.judge]
base_url = "https://api.openai.com/v1"
model = "your-pinned-judge-model"
api_key_env = "OPENAI_API_KEY"   # the variable that holds the key

[eval]
judge_token_limit = 100000
```

- Use is added up across all runs and restarts in `eval/runs/judge-ledger.jsonl`, relative to the
  working directory: time, run, question id, model and tokens, with no question or answer text. A
  call with no reported usage is charged an estimate.
- At the limit, or when the server says the quota is used up, judging stops and the command exits 1.
  The answers stay saved and the run is `incomplete`. Raise the limit and run `eval-judge` again.
- The limit can be passed by one call, and concurrent commands can each pass it by one, so also set
  a limit with your provider.
- Request fields differ between providers and models: `max_tokens_field` (`max_tokens` or
  `max_completion_tokens`) and `send_temperature` adjust them. Check your provider's current rules.
  Rate limits (HTTP 429) are retried (`rate_limit_retries`).
- The judge is sent only the question, the reference answer and the system's answer.

### `agentmem eval-compare BASE RUN... [--json FILE]`

Compares finished runs question by question and prints Markdown tables: the difference of each `RUN`
minus `BASE` in judge accuracy and token F1, overall, by query type, by category and for update
questions, with 95% intervals clustered by conversation, then errors and costs. With fewer than two
clusters there is no interval. Runs whose questions or judge differ, or that are not complete, are
refused (exit 2). Different answer models, embedders or commits give a warning. `--json FILE` also
writes the numbers.

```bash
agentmem eval-compare eval/runs/vector_rag eval/runs/agentmem --json eval/runs/comparison.json
```

### `agentmem eval-sample RUN... --n N --seed S --out DIR`

Draws N judged answers, equally from the runs, for a blind human check of the judge. `DIR` gets
`answers.csv` (question, reference, answer and an empty `human_verdict`, in random order, without
the system's name) and `key.json` (which run, and the judge's verdict). Each run needs enough judged
answers, and existing files are not overwritten.

```bash
agentmem eval-sample eval/runs/vector_rag eval/runs/agentmem --n 100 --seed 42 --out eval/runs/human-check
```

### `agentmem eval-agreement DIR`

Fill in `human_verdict` with `correct` or `incorrect` without opening `key.json`, save the file as
UTF-8 CSV, then run this. It prints agreement and Cohen's kappa, overall and per system, and counts
the rows left empty.

```bash
agentmem eval-agreement eval/runs/human-check
```

## Config file

`agentmem.toml` is read from the working directory, or from `--config`. A full commented example, with
every default, is in [`agentmem.example.toml`](../agentmem.example.toml). Any key can also be set from
the environment, for example `AGENTMEM_RESOLVER__LEXICAL_THRESHOLD=0.9`. Flags override the config.

```toml
db_path = ".agentmem/memory.duckdb"

[[sources]]
path = "~/notes"
kind = "markdown"          # markdown | pdf | code | text; omit for every supported type
# project = "My Project"   # the project name the extractor sees with each file's path; unset:
#                          # pyproject.toml / package.json / Cargo.toml / README title, else the directory name

[embedding]
provider = "fastembed"     # or "hashing" (no model download)
model = "BAAI/bge-small-en-v1.5"

[models.extraction]
base_url = "http://localhost:8080/v1"
model = "qwen2.5-7b-instruct"

[models.gardener]
base_url = "http://localhost:8080/v1"
model = "qwen2.5-7b-instruct"

[models.synthesis]
base_url = "http://localhost:8080/v1"
model = "qwen2.5-7b-instruct"

[resolver]
lexical_threshold = 0.85
vector_threshold = 0.88

[gardener]
interval_seconds = 300
idle_seconds = 30
batch_size = 200
dedup_threshold = 0.9

[decay]
enabled = false
half_life_days = 90
archive_below = 0.15

[ablation]
disable_gardener = false
overwrite_only = false
tiering_mode = "all-small"   # all-small | tiered | frontier-only
source_fallback = "auto"     # auto | always | off

[query]
fallback_min_claim_score = 0.6   # auto: add source passages below this best claim score (0..1)
fallback_max_passages = 5        # at most this many source passages (1..20)
```

## Reasoning models and a single local server

If one llama-server (or Ollama) serves every task, one table is enough. `[models.gardener]`,
`[models.synthesis]` and `[models.judge]` inherit each key they do not set from `[models.extraction]`
(ADR-0010); a key set in their own table wins. `[models.frontier]` inherits too but must name its own
`model`. A table with a different `base_url` does not inherit the API key.

```toml
[models.extraction]
base_url = "http://localhost:8080/v1"
model = "qwen3-8b"
timeout_seconds = 180
max_tokens = 4096
extra_body = { chat_template_kwargs = { enable_thinking = false } }
```

- **Turn thinking off.** `extra_body` is merged into every request body. For Qwen3 on llama-server,
  `chat_template_kwargs = { enable_thinking = false }` stops the model spending its token budget on
  reasoning. It cannot set `model`, `messages`, `max_tokens`, `temperature`, `response_format` or
  `stream`, and it must be at most 8 KiB. If a model still thinks, AgentMem reads `reasoning_content`
  and `<think>` blocks, and raises a token-limit error that names `max_tokens` when the budget runs out.
- **Timeout.** `timeout_seconds` (default 60) applies to each request and must cover `max_tokens` at
  the server's speed. At 30 tokens per second, 4096 tokens take about 137 s, so use 180 or more. A
  call site's `max_tokens` is a floor: the configured `max_tokens` is never lowered.
- **Environment form.** `AGENTMEM_MODELS__EXTRACTION__EXTRA_BODY` takes a JSON object:

  ```bash
  export AGENTMEM_MODELS__EXTRACTION__EXTRA_BODY='{"chat_template_kwargs": {"enable_thinking": false}}'
  ```

  It gives the same `extra_body` as the TOML above.

`agentmem eval` prints the host, model, timeout and `extra_body` keys for each task to stderr before a
run, so you can check that every task reaches the server you expect.

Security note: an `./agentmem.toml` found in the working directory without `--config` may have come
with a cloned repository, so it may not set `api_key_env` or a non-loopback `base_url` for a model with
an API key. If you trust the file, pass it with `--config`.
