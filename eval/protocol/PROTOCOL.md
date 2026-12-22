# Comparison protocol: does AgentMem beat plain hybrid RAG with small local models?

**Status: DRAFT for the human to edit and approve.** Everything marked **PROPOSAL** is undecided:
keep it, change it or remove it before approving. No run made before approval counts.

Approval (leave empty until the human approves):

| Approved by | Date | Commit |
| ----------- | ---- | ------ |
|             |      |        |

To approve: edit this file and `configs/`, commit, then fill in the line with the date and that
commit's hash, and commit again. A change after results have been seen is written down under
[Changes after approval](#changes-after-approval).

## 1. Question and claim

Does AgentMem (a bitemporal claim graph with a consolidating Gardener) answer questions about
changing memory better than hybrid vector RAG, when a small local model does all the local work?
A negative result is a valid outcome.

The main claim is about **small local models, 3B–9B**. If `gemma-4-E2B-it` passes the small-model
check, the claim is worded **"small local models up to 9B"** instead. The paper names the exact
models tested, with their effective and total parameter counts from the model card. The 27B model is
a second data point, to show whether a weak result comes from the approach or from the small model.

## 2. Hypotheses

Differences are in judge accuracy, on the same questions.

- **H1 (main):** full AgentMem beats `vector_rag` on temporal and knowledge-update questions.
- **H2:** full AgentMem loses no meaningful accuracy (more than 0.05) on the other questions.
- **H3:** the gain comes from the graph, not only from falling back to source text: AgentMem with
  `--source-fallback off` (claims only) still beats `vector_rag` on temporal and update questions.
- **H4:** the Gardener and versioning matter: `--disable-gardener` and `--overwrite-only` score lower
  than full AgentMem on temporal and update questions.

## 3. Datasets

| Part        | Data                                                                            | Use                                                                |
| ----------- | ------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| Development | `drift` (14 questions) and LoCoMo conversations `conv-26`, `conv-30`, `conv-41` | prompts, thresholds, bug fixes, the check, the trial and the pilot |
| Held out    | the other LoCoMo conversations and all of LongMemEval                           | stage 2 only, after a "go"                                         |

- LoCoMo is split by conversation, never by question. The three development conversations are the
  first three in the file, so they were not chosen by result. Add any conversation
  that someone has already tuned on to `splits.toml`.
- `eval/protocol/splits.toml` lists the development conversations. `agentmem eval` refuses held-out
  questions without `--held-out`.
- LoCoMo has no knowledge-update label, so claims about updates rest on `drift` and LongMemEval.
- GraphRAG-Bench is not part of this comparison.
- Earlier `drift` scores are not comparable with new ones: both systems now get the same chunks.
- LoCoMo is licensed CC BY-NC 4.0 (non-commercial use only). The data is never committed.

## 4. Systems

| Name                                        | How it is run           | Model         |
| ------------------------------------------- | ----------------------- | ------------- |
| `vector_rag` (hybrid dense + BM25 baseline) | `--system vector_rag`   | small and 27B |
| AgentMem, full                              | `--system agentmem`     | small and 27B |
| AgentMem, claims only                       | `--source-fallback off` | small         |
| AgentMem, no Gardener                       | `--disable-gardener`    | small         |
| AgentMem, overwrite only                    | `--overwrite-only`      | small         |

Stage 2 adds at least one external memory system. It is not built yet and is chosen after the pilot.

**Equal settings**, set in both configs: the same chunks from one chunker, `top_k = 10`,
`context_max_chars = 12000`, `passage_max_chars = 1500`, `fallback_max_passages = 10`, temperature 0
and seed 42. The same answer model, embedder, judge and questions.

Differences that remain, and why: AgentMem may make a second answer call in `auto` fallback mode,
and it spends model calls on extraction and the Gardener at ingest. Both are part of the approach;
they are reported as costs. `passage_max_chars` and `fallback_max_passages` only affect AgentMem,
whose evidence is claims plus passages within the same character budget; `vector_rag` shows whole
chunks, which are at most 1500 characters.

## 5. Models

| Role                                   | Model                                                  | Config               |
| -------------------------------------- | ------------------------------------------------------ | -------------------- |
| Small: extraction, Gardener, answering | `gemma-4-E2B-it`                                       | `configs/small.toml` |
| Second data point                      | `Qwen3.8-27B-oQ4e-mtp`                                 | `configs/large.toml` |
| Embedder                               | `BAAI/bge-small-en-v1.5`                               | both                 |
| Judge                                  | one OpenAI model (6 Luna), pinned to an exact snapshot | both                 |

If the small model fails the check, the next candidate is `gemma-4-E4B-it`, then a 7B–9B model.
Every candidate tried is reported, including the ones that failed. To try one,
change `model` in `configs/small.toml`, commit, and write to new output directories.

## 6. Metrics and statistics

- **Primary metric:** judge accuracy, paired question by question, with a 95% Student t interval
  clustered by conversation (`eval-compare`). Reported overall, by query type, by category and for
  update questions.
- **Secondary:** token F1, the same way.
- **Errors:** system errors, judge errors and unreadable verdicts are counted per run and never
  dropped silently. A second table counts system errors as wrong answers.
- **Costs:** ingest time, P50 and P95 query latency, model calls and tokens per question.
- **The pilot cannot prove much.** With 3 LoCoMo conversations the t factor is 4.30 (against 1.96
  for a large sample), so **pilot intervals will be wide**. `drift` is one cluster and gets no
  interval. With 7 held-out conversations the factor is 2.45.

## 7. Judge

One OpenAI model, pinned to an exact version and the same for every run. It only grades: it never
extracts, consolidates or answers. It receives the question, the reference answer and the system's
answer, and nothing else.

**The current OpenAI request rules are unverified.** The configs assume that the judge wants
`max_completion_tokens` and rejects a non-default temperature, so they set
`max_tokens_field = "max_completion_tokens"` and `send_temperature = false`. The judge therefore
runs at the server's default temperature. **Before the judge trial, check the current OpenAI
documentation** (request fields, temperature, the exact snapshot name and prices) and correct both
configs. A wrong setting shows up as HTTP 400 on the first answer.

The key is read from the environment variable `OPENAI_API_KEY`. Never write it into a file in this
repository.

The human check: a random sample of judged pilot answers is graded blind. 100 answers;
the judge is trusted if agreement is at least 0.90 and Cohen's kappa at least 0.70. If not, the
disagreements are reported and the judge is not changed after results have been seen without
writing it down below.

## 8. Small-model pass mark

Set before the check is run. The small model passes if, on development data:

1. the extraction failure rate (`extraction_failure_rate` in `summary.json`) is at most 0.10 on
   both benchmarks;
2. of the `agentmem` questions judged wrong, at most half have the miss diagnosis stage
   `extraction`; and
3. judge accuracy on development LoCoMo is at least 0.30 for both `agentmem` and `vector_rag`.

Items 2 and 3 use `diagnosis` in the result lines and the verdicts from step 4.

## 9. Spending limit

- Set by the human, in tokens, as `[eval] judge_token_limit` in both configs. The configs ship
  without it, so the judge cannot run until it is set.
- **Trial cap 100000 tokens.** The trial grades at most 50 development answers and
  prints the tokens used and the average per answer.
- **Spending limit:** not decided; set it from the trial. Estimate = average tokens per answer ×
  answers still to grade (check, pilot, and stage 2), plus a margin ( 50%), plus what
  the trial has used. The ledger, `eval/runs/judge-ledger.jsonl`, adds up across all runs.
- **No pilot judging starts before the limit is set.**
- The limit can be passed by one call and does not see other use of the key, so also set a limit in
  the OpenAI account.

## 10. Go/no-go rule

The human decides from the pilot report, using this as the default:

- **Go** if, on development data, full AgentMem minus `vector_rag` with the small model is at least
  +0.05 on LoCoMo temporal questions or on `drift` update questions, neither of those two is
  negative, and LoCoMo overall is not below −0.05. An interval above zero is **not** required at
  the pilot, because of its width.
- **Change the approach** if AgentMem is ahead only on some of these, or if the claims-only run
  shows that the gain comes from the source passages and not from the graph.
- **Stop** if full AgentMem is behind `vector_rag` with both the small and the 27B model.

**Stage 2 success:** on held-out data, the H1 difference is above zero with its 95%
interval above zero, and H2 holds.

## 11. Commands

Run everything from the repository root, on one commit, with no `AGENTMEM_*` variables set (they
override the configs). `--resume` refuses a run whose commit, settings or questions differ, and
`eval-compare` warns when commits differ, so commit any change before a set of runs.

Start the small model's server at `http://localhost:8080/v1` and the 27B model's at
`http://localhost:8081/v1` (for example with llama-server).

Setup:

```bash
uv sync --extra dev --extra embed
uv run python -c "from agentmem.eval.datasets import locomo; locomo.download()"
```

An interrupted run is continued by repeating its command with `--resume` added.

### Step 1: approve this protocol (human)

See the approval line above.

### Step 2: small-model check, answers only (human)

```bash
uv run agentmem eval drift --config eval/protocol/configs/small.toml --system agentmem --no-judge --out eval/runs/check/drift-agentmem
uv run agentmem eval drift --config eval/protocol/configs/small.toml --system vector_rag --no-judge --out eval/runs/check/drift-vector_rag
uv run agentmem eval locomo --split dev --config eval/protocol/configs/small.toml --system agentmem --no-judge --out eval/runs/check/locomo-agentmem
uv run agentmem eval locomo --split dev --config eval/protocol/configs/small.toml --system vector_rag --no-judge --out eval/runs/check/locomo-vector_rag
```

`summary.json` in each directory has the extraction failure rate and, for `agentmem`, the miss
diagnosis. Neither needs a judge.

### Step 3: judge trial (human)

First check the OpenAI request rules (section 7), name the judge model in both configs, set
`judge_token_limit` to the trial cap in both, and export `OPENAI_API_KEY`.

```bash
uv run agentmem eval-judge eval/runs/check/drift-agentmem eval/runs/check/drift-vector_rag eval/runs/check/locomo-agentmem eval/runs/check/locomo-vector_rag --sample 50 --seed 42 --config eval/protocol/configs/small.toml
```

Note the tokens used and the average per answer, then set the spending limit (section 9). Commit the
edited configs, so that the pilot runs on a clean, single commit.

### Step 4: grade the check in full and apply the pass mark (human)

```bash
uv run agentmem eval-judge eval/runs/check/drift-agentmem eval/runs/check/drift-vector_rag eval/runs/check/locomo-agentmem eval/runs/check/locomo-vector_rag --config eval/protocol/configs/small.toml
```

If the model fails the pass mark, repeat from step 2 with the next candidate.

### Step 5: pilot (human)

Small model, five configurations, on `drift`:

```bash
uv run agentmem eval drift --config eval/protocol/configs/small.toml --system vector_rag --no-judge --out eval/runs/pilot/drift-vector_rag
uv run agentmem eval drift --config eval/protocol/configs/small.toml --system agentmem --no-judge --out eval/runs/pilot/drift-agentmem
uv run agentmem --source-fallback off eval drift --config eval/protocol/configs/small.toml --system agentmem --no-judge --out eval/runs/pilot/drift-claims-only
uv run agentmem --disable-gardener eval drift --config eval/protocol/configs/small.toml --system agentmem --no-judge --out eval/runs/pilot/drift-no-gardener
uv run agentmem --overwrite-only eval drift --config eval/protocol/configs/small.toml --system agentmem --no-judge --out eval/runs/pilot/drift-overwrite-only
```

The same on development LoCoMo:

```bash
uv run agentmem eval locomo --split dev --config eval/protocol/configs/small.toml --system vector_rag --no-judge --out eval/runs/pilot/locomo-vector_rag
uv run agentmem eval locomo --split dev --config eval/protocol/configs/small.toml --system agentmem --no-judge --out eval/runs/pilot/locomo-agentmem
uv run agentmem --source-fallback off eval locomo --split dev --config eval/protocol/configs/small.toml --system agentmem --no-judge --out eval/runs/pilot/locomo-claims-only
uv run agentmem --disable-gardener eval locomo --split dev --config eval/protocol/configs/small.toml --system agentmem --no-judge --out eval/runs/pilot/locomo-no-gardener
uv run agentmem --overwrite-only eval locomo --split dev --config eval/protocol/configs/small.toml --system agentmem --no-judge --out eval/runs/pilot/locomo-overwrite-only
```

The 27B model, two configurations:

```bash
uv run agentmem eval drift --config eval/protocol/configs/large.toml --system vector_rag --no-judge --out eval/runs/pilot/drift-27b-vector_rag
uv run agentmem eval drift --config eval/protocol/configs/large.toml --system agentmem --no-judge --out eval/runs/pilot/drift-27b-agentmem
uv run agentmem eval locomo --split dev --config eval/protocol/configs/large.toml --system vector_rag --no-judge --out eval/runs/pilot/locomo-27b-vector_rag
uv run agentmem eval locomo --split dev --config eval/protocol/configs/large.toml --system agentmem --no-judge --out eval/runs/pilot/locomo-27b-agentmem
```

One repeat of full AgentMem with the small model, to see how much a rerun varies:

```bash
uv run agentmem eval drift --config eval/protocol/configs/small.toml --system agentmem --no-judge --out eval/runs/pilot/drift-agentmem-repeat
uv run agentmem eval locomo --split dev --config eval/protocol/configs/small.toml --system agentmem --no-judge --out eval/runs/pilot/locomo-agentmem-repeat
```

Then grade all answers, with the spending limit set:

```bash
uv run agentmem eval-judge eval/runs/pilot/drift-vector_rag eval/runs/pilot/drift-agentmem eval/runs/pilot/drift-claims-only eval/runs/pilot/drift-no-gardener eval/runs/pilot/drift-overwrite-only eval/runs/pilot/drift-27b-vector_rag eval/runs/pilot/drift-27b-agentmem eval/runs/pilot/drift-agentmem-repeat --config eval/protocol/configs/small.toml
uv run agentmem eval-judge eval/runs/pilot/locomo-vector_rag eval/runs/pilot/locomo-agentmem eval/runs/pilot/locomo-claims-only eval/runs/pilot/locomo-no-gardener eval/runs/pilot/locomo-overwrite-only eval/runs/pilot/locomo-27b-vector_rag eval/runs/pilot/locomo-27b-agentmem eval/runs/pilot/locomo-agentmem-repeat --config eval/protocol/configs/small.toml
```

### Step 6: compare, check the judge and report (human)

The first run of `eval-compare` is the base; differences are run minus base. A warning that the
answer models differ is expected for the 27B runs.

```bash
uv run agentmem eval-compare eval/runs/pilot/drift-vector_rag eval/runs/pilot/drift-agentmem eval/runs/pilot/drift-claims-only --json eval/runs/pilot/drift-against-vector_rag.json
uv run agentmem eval-compare eval/runs/pilot/locomo-vector_rag eval/runs/pilot/locomo-agentmem eval/runs/pilot/locomo-claims-only --json eval/runs/pilot/locomo-against-vector_rag.json
uv run agentmem eval-compare eval/runs/pilot/drift-agentmem eval/runs/pilot/drift-claims-only eval/runs/pilot/drift-no-gardener eval/runs/pilot/drift-overwrite-only eval/runs/pilot/drift-agentmem-repeat
uv run agentmem eval-compare eval/runs/pilot/locomo-agentmem eval/runs/pilot/locomo-claims-only eval/runs/pilot/locomo-no-gardener eval/runs/pilot/locomo-overwrite-only eval/runs/pilot/locomo-agentmem-repeat
uv run agentmem eval-compare eval/runs/pilot/drift-27b-vector_rag eval/runs/pilot/drift-27b-agentmem
uv run agentmem eval-compare eval/runs/pilot/locomo-27b-vector_rag eval/runs/pilot/locomo-27b-agentmem
uv run agentmem eval-sample eval/runs/pilot/locomo-vector_rag eval/runs/pilot/locomo-agentmem --n 100 --seed 42 --out eval/runs/pilot/human-check
```

Fill in `human_verdict` in `eval/runs/pilot/human-check/answers.csv` without opening `key.json`,
then:

```bash
uv run agentmem eval-agreement eval/runs/pilot/human-check
```

The pilot report gives the tables, costs, errors, judge agreement, every small model tried, and the
decision: **go, change or stop**.

### Stage 2: held-out data (only after a "go")

Do not run these before. Fix the settings and commit first; nothing is tuned on held-out results.
LongMemEval ingests every question separately, so it is much slower than LoCoMo.

```bash
uv run agentmem eval locomo --split held-out --held-out --config eval/protocol/configs/small.toml --system vector_rag --no-judge --out eval/runs/stage2/locomo-vector_rag
uv run agentmem eval locomo --split held-out --held-out --config eval/protocol/configs/small.toml --system agentmem --no-judge --out eval/runs/stage2/locomo-agentmem
uv run agentmem eval longmemeval --held-out --config eval/protocol/configs/small.toml --system vector_rag --no-judge --out eval/runs/stage2/longmemeval-vector_rag
uv run agentmem eval longmemeval --held-out --config eval/protocol/configs/small.toml --system agentmem --no-judge --out eval/runs/stage2/longmemeval-agentmem
uv run agentmem eval-judge eval/runs/stage2/locomo-vector_rag eval/runs/stage2/locomo-agentmem eval/runs/stage2/longmemeval-vector_rag eval/runs/stage2/longmemeval-agentmem --config eval/protocol/configs/small.toml
uv run agentmem eval-compare eval/runs/stage2/locomo-vector_rag eval/runs/stage2/locomo-agentmem
uv run agentmem eval-compare eval/runs/stage2/longmemeval-vector_rag eval/runs/stage2/longmemeval-agentmem
```

Before stage 2, decide which other configurations to repeat on held-out data, whether LongMemEval
is run in full or as a seeded sample (`--sample N --seed S`), and add the external system

## Changes after approval

| Date | Commit | Change and reason |
| ---- | ------ | ----------------- |
|      |        |                   |
