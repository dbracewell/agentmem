# Repo and Paper Drift corpus

A small invented project, "Lanternfish" (a tide gauge logger), and the paper about it. Its README,
configuration, code and paper draft change over 2025, so that answers go out of date. All text was
written for AgentMem; none of it describes a real project, person or result.

- `sources.jsonl`: full versions of each file, oldest first.
- `questions.jsonl`: timestamped question and answer pairs. `tests_update` marks questions whose
  answer depends on something that changed.

The format is documented in `src/agentmem/eval/datasets/drift.py`. Load it with:

```python
from agentmem.eval.datasets import drift

items = list(drift.load("eval/corpora/drift"))
```
