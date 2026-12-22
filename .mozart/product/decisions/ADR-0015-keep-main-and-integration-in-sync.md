# ADR-0015: Fix the red `main` through a real merge, and never promote on a red `ci-ok`

Status: proposed (F-20, 2026-12-22). Adds to ADR-0007; its order and its `ci-ok` gate still apply.

## Context
PR 193 (sprint-04 promotion) was merged into `main` with `ci-ok` red. One test failed:
`tests/test_s023_docs_and_routing_tester.py`, case `config-docstring`. What git shows:

- S-023 rewrote the trust text in the `config.py` docstring on `mozart/integration` (`c8e535a`). That
  version contains every phrase the test needs, and S-023's own PR was green.
- `main` before PR 193 (`18e303a`) has the older sentence: "whether or not an API key is configured".
- Promotions are squash merges, so git does not know `main` contains the integration commits. The last
  recorded merge base is `d4951f6` (the sprint-01 promotion). Both branches have changed the docstring
  since then, so promoting it conflicts.

The likely cause is therefore that the conflict was resolved with `main`'s wording. This is an
inference: PR 193's merge commit was not in the local clone when this was written.

The test stops at its first failed assertion. `main`'s older text also lacks `models.*.extra_body` and
`embedding.cache_dir`, which are asserted after "with or without". Changing only the reported phrase
may uncover the next failure.

## Decision
1. **Restore the whole trust block, not one phrase.** The `config.py` docstring uses S-023's block from
   `c8e535a` word for word. The test and `agentmem.example.toml` are not changed.
2. **Bring `main` into `mozart/integration` with a merge commit.** The fix story does this on its
   branch. Its PR must be merged with "Create a merge commit", not squash: a squash drops the second
   parent and the same conflict returns at the next promotion. Mozart is set to `merge_method: squash`,
   so the human merges this one PR.
3. **Promote straight after the fix**, before other stories start. The push run on `main` is F-20's
   last criterion and needs a human merge, so it is a sprint step and not part of the story.
4. **Repeat the sync after every promotion**, before the next stories branch. Promotion conflicts are
   resolved on `mozart/integration`, where CI checks the result, never in the promote PR's web editor.
5. **Do not merge with `ci-ok` red.** Recommended: the human enables branch protection requiring
   `ci-ok` on `main` and `mozart/integration` (follow-up U-50). It needs admin rights.

## Consequences
- The sprint starts with one small serial story and an extra promotion.
- One manual merge per promotion until Mozart can do the sync itself.
- Without branch protection, point 5 is only a convention and a red merge can happen again.
