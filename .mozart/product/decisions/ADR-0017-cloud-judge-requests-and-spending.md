# ADR-0017: A cloud judge uses the same client, with per-model request settings and a token limit

Status: proposed (F-13, F-21, 2026-12-22). Extends ADR-0003 and ADR-0009.

## Context
The judge will be an OpenAI model. The client always sends `max_tokens` and `temperature`, does not retry
HTTP 429 and does not read token use. As far as we know, newer OpenAI models want
`max_completion_tokens` and reject a non-default `temperature`. **This was not verified: the OpenAI docs
could not be opened while this was written.** Paid calls also need a limit that code enforces.

## Decision
1. **Keep the one OpenAI-compatible client; add no OpenAI SDK.** Two settings on each `[models.*]` table
   change the request: `max_tokens_field` (`max_tokens` or `max_completion_tokens`) and
   `send_temperature`. Defaults keep today's request byte for byte. Both work whichever way the docs turn
   out, so the unverified point affects only the example config. `max_completion_tokens` joins the
   reserved `extra_body` keys. Both settings belong to an endpoint, so they are not inherited by a table
   with another `base_url` (ADR-0010).
2. **HTTP 429 is retried with a wait**, using `Retry-After` when it is a number of seconds, else
   exponential backoff, at most 60 s per wait and `rate_limit_retries` times. If the error code says the
   quota is used up, there is no retry: `LLMQuotaError` stops judging. The client compares that code with
   a fixed value and never logs or raises text from the reply.
3. **Token use is counted in the client** from the reply's `usage`, per task, with the model name the
   server reports. This also gives F-21 its model-call costs.
4. **A judge that is not on this machine needs `[eval] judge_token_limit`.** Without it, judging does not
   start. Use is added up in a ledger, `eval/runs/judge-ledger.jsonl`, across runs and restarts, because
   the pilot is many commands and a per-command limit would not bound its cost. A call with no reported
   usage is charged a cautious estimate.
5. **The key comes only from `api_key_env`** in the protocol's config files.

## Consequences
- The limit is in tokens, not money. The human converts it using current prices, and should also set a
  limit in the OpenAI account, because ours can be exceeded by one call and does not see other use.
- Someone must check the current OpenAI docs before the trial. The trial itself shows a wrong setting at
  once, as HTTP 400 on the first answer.
