# ADR-0013: Give the extractor the source path and project name

Status: accepted (2026-12-21, F-19)

## Context
The extraction prompt only sees chunk text. `DEFAULT_PORT = 9200` in `repo/serve.py` cannot become a
claim about "the Lanternfish server" because nothing in the chunk names the project. The feature's
default for the project name is the source root directory name, but in the drift corpus that is
`repo`, which would not help.

## Decision
- `extraction_prompt(..., context=SourceContext(path, project, kind))`. The context is a block
  before the source markers, values JSON-quoted, cleaned (`clean_text`) and capped (path 200,
  project 100 characters), and stated as data. Code files get one extra instruction to state
  constants and defaults as facts about the project or its component.
- Project name, first that exists: `[[sources]] project` → document `metadata["project"]` → detected
  from the source root (`pyproject.toml` `[project].name`, `package.json` `name`, `Cargo.toml`
  `[package].name`, the first `# ` heading of the README) → the root directory name. Detection is a
  pure function over a path → text map (`ingest/project.py`), so the eval adapter can apply it to
  benchmark inputs grouped by their first path segment and pass the result as metadata.
- Path for observations comes from `metadata["path"]` (or `metadata["source"]`); observations
  without a file-like path get no context, as today.
- `default_port` is added to `predicates.toml` as single-valued, so a new port supersedes the old one.

## Consequences
- A README heading is untrusted text that now reaches the prompt; it gets the same treatment as
  source text (delimited, cleaned, never in the instructions).
- Extraction prompts grow by a few lines per chunk.
- Changing a source's project name changes only future extractions; already stored claims keep their
  subjects (the Gardener's dedup can merge "repo server" into "Lanternfish server" if both appear).
