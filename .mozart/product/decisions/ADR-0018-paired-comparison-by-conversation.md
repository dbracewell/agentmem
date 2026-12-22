# ADR-0018: Compare runs question by question, with intervals clustered by conversation

Status: proposed (F-13, F-21, 2026-12-22)

## Context
LoCoMo has 10 conversations with many questions each. Questions about one conversation share its
extraction, so they are not independent, and treating them as such makes intervals far too narrow. A
percentile bootstrap over conversations is the usual fix, but it is known to be too narrow with few
clusters, and here there are about 3 in development and 7 held out.

## Decision
1. **Difference in judge accuracy over paired questions**, with a cluster-robust standard error and a
   Student t interval on `G - 1` degrees of freedom, where `G` is the number of clusters. The cluster is
   the conversation (LoCoMo), the corpus (GraphRAG-Bench), the question (LongMemEval) or the whole of
   `drift`. The method is deterministic and needs no new dependency.
2. **With fewer than 2 clusters there is no interval**, and the output says so. The number of clusters is
   always printed next to an interval.
3. **`eval-compare` refuses** runs whose question sets, question contents or judge differ. It warns when
   answer models, embedders or code versions differ, since the 27B comparison does so on purpose.
4. **Nothing is dropped silently.** The main result uses questions with a verdict in both runs. Errors,
   judge errors and unreadable verdicts are counted per run. A second result counts a system error as a
   wrong answer, so a system cannot gain by failing on hard questions.

## Consequences
- **The pilot cannot prove much.** With 3 conversations the t factor is 4.30, against 1.96 for a large
  sample, so pilot intervals will be wide. The go/no-go rule should not require an interval above zero.
- With 7 held-out conversations the factor is 2.45. LongMemEval, with one cluster per question, supplies
  most of the statistical strength in stage 2.
- LoCoMo has no knowledge-update label. Claims about updates rest on LongMemEval and `drift`.
