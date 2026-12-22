# ADR-0008: Verify loaders on local real data, stream JSON arrays with the stdlib, pin files by SHA-256

Status: accepted (F-17, added 2026-12-21). Builds on ADR-0001 (few dependencies) and §6 (offline tests).

## Context
The LongMemEval, LoCoMo and GraphRAG-Bench loaders were written from the published formats and tested
only on synthetic fixtures (follow-ups U-26, U-28, U-33, U-38). The human has now put the real files in
the git-ignored `eval/data/` directory. Agents have no network access, so all verification uses these
local copies.

- `read_records()` in `eval/datasets/_common.py` calls `json.load` on the whole file. That is fine for
  most files, but `longmemeval_m_cleaned.json` is about 2.7 GB (one top-level JSON array of about 500
  records, each several MB), so `--limit 1` still needs many GB of memory (U-27).
- `download_file()` already hashes the bytes as it streams them and checks a pin before `os.replace`.
  But every `SHA256` pin is empty, so in practice nothing is checked (U-31, U-57).
- The real-data tests must not break the offline CI run (F-16), which has no `eval/data/`.

## Decision
1. **Streaming with the stdlib only.** Add `iter_json_array(path, how_to_download) -> Iterator[Any]` to
   `_common.py`. It reads the file in fixed-size text blocks (e.g. 1 MiB) and decodes one element at a
   time with `json.JSONDecoder.raw_decode`, skipping whitespace and commas between elements. It keeps
   only the current element plus one unconsumed block in memory. If the file does not start with `[`,
   is cut off, or has malformed JSON, it raises `DatasetError` with the path and byte offset. All three
   loaders read their array files through it, and `load(path, limit)` keeps using `islice`, so a limit
   stops the read early. `read_records()` stays for small files and existing callers. No `ijson` or
   other new dependency.
2. **Pins live in the loader modules.** The existing `SHA256` constants (`longmemeval.SHA256[variant]`,
   `locomo.SHA256`, `graphrag_bench.SHA256["Corpus/medical.json"]`, …) are filled with lowercase hex
   digests computed from the local files. A pin is set for every file listed in F-17, and a test checks
   that none is left empty. `download()` passes the pin through, as it does now. A mismatch deletes the
   `.part` file and raises `DatasetError`, and the existing file is left as it was.
3. **Download URLs stay the same.** Revision ids for the upstream sources cannot be looked up offline
   (F-17 default). If the upstream file changes, the SHA-256 pin now makes the download fail loudly.
   URLs can be switched to fixed revisions later, once the human supplies the ids.
4. **GraphRAG-Bench supports `medical` and `novel` only.** These are the subsets that are present. The
   loader keeps its subset list explicit, so adding a subset later means adding a file name and a pin.
5. **Two test tiers for real data**, both marked and both offline:
   - `realdata` (new marker, **not** deselected by default): parse real files and run `agentmem eval`
     with `--limit`. Each test skips with a clear reason when its file is missing, through the
     `real_data` fixture in `tests/eval/conftest.py`. CI has no `eval/data/`, so these tests skip
     there. Locally they run with the normal `uv run pytest -q`, so they must stay fast: full parse
     only for oracle, LoCoMo and GraphRAG-Bench; `limit` for `s` and `m`. The pin check hashes only
     the small files.
   - `bench` (existing, deselected by default): slow checks such as hashing `s`/`m` against their
     pins and fully parsing `s`. Run them with `uv run pytest -m bench`.
6. **Fixtures follow the real format.** Whatever a loader fix changes (field names, nesting,
   `question_type` values) is reflected in the synthetic fixtures under `tests/fixtures/`. That way the
   offline CI tests cover the real layout, not the guessed one. Fixtures are small hand-written
   samples, not excerpts copied from the datasets.

## Consequences
- Memory use when streaming `m` is bounded by the largest single record (a few MB) plus one block. A
  `realdata` test asserts this with `tracemalloc`: peak < 256 MiB for `--limit 1`. Decoded Python
  objects take several times the size of their JSON, and `json.load` would need many GB.
- No new runtime dependency. The streaming reader is about 60 lines of code with its own unit tests:
  whitespace, nested strings that contain `]` or `,`, elements split across blocks, truncated files,
  an empty array, and a non-array top level.
- Dataset files are never committed. `eval/data/` stays in `.gitignore`.
- When an upstream dataset changes, someone has to recompute its pin by hand. This is intended.
