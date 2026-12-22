# ADR-0009: Read reasoning-model replies, honour the configured token budget, pass extra request fields

Status: accepted (2026-12-21, F-18)

## Context
The first real `agentmem eval drift --system agentmem` run against a local llama-server serving a
reasoning model (Qwen3-style) failed on every item. The human confirmed with `curl` that the server's
completion has the answer in `message.content` and the thinking in `message.reasoning_content`. When
the token budget runs out during thinking, the server replies `finish_reason: "length"` with a
`message` that has **no `content` key**. `OpenAICompatibleClient._chat` reads only
`choices[0].message.content`, so it reported "the model server reply is not a chat completion". Two
more things made this worse:
- Call sites pass fixed limits (synthesis 512, query router 32, community summary 400) that **replace**
  the configured `max_tokens`, so raising `max_tokens` cannot help those calls.
- Raising `max_tokens` (8192, 80192) did not fix the run. Thinking has to be switched off or limited,
  and that is a server-specific request field (`chat_template_kwargs.enable_thinking` for Qwen3 on
  llama-server).

## Decision
In `src/agentmem/llm/openai_compat.py` (ADR-0003 stays the model access decision):
1. **Reply reading** moves into one function, `_read_reply(data) -> _Reply(text, finish_reason)`.
   - `<think>…</think>` blocks in `content` are removed before the text is used.
   - If `content` is missing, `null` or empty after stripping, a non-empty `reasoning_content` is used
     instead, unless `finish_reason` is `length`.
   - Errors say which part was missing: "no choices", "choice has no message", "message has no text
     content (finish_reason=…)". The `finish_reason` value is printed only if it is one of the known
     values (`stop`, `length`, `content_filter`, `tool_calls`, `function_call`); anything else is shown
     as `other`. Reply bodies are never quoted.
2. **Token limit**: a new `LLMTokenLimitError(LLMError)` in `llm/base.py`. Raised when
   `finish_reason == "length"` and there is no usable answer, or when `complete_json` cannot parse the
   answer and `finish_reason == "length"`. Message: "the model hit max_tokens (N) before answering;
   raise max_tokens for this model or turn thinking off (extra_body)". `complete()` with
   `finish_reason == "length"` and some text returns the text and logs a warning.
3. **JSON answers** are parsed by a new `extract_json_object(text)` in `llm/base.py`: strict parse
   first, then without a Markdown code fence, then the last balanced top-level `{…}` in the text
   (found with `json.JSONDecoder.raw_decode`). `parse_json_object` stays as it is for its other
   callers.
4. **Token budget floor**: the request sends `max(call_site_max_tokens, settings.max_tokens)`. A call
   site's value works as a minimum and never lowers the configured budget.
5. **Extra request fields**: `ModelSettings.extra_body: dict[str, Any] = {}` is merged into every
   request body. It cannot set the keys the client owns (`model`, `messages`, `max_tokens`,
   `temperature`, `response_format`, `stream`); config validation rejects those and names the key.
   It must serialise to JSON and be at most 8 KiB. It can be set in `agentmem.toml` and through
   `AGENTMEM_MODELS__<TASK>__EXTRA_BODY='{"chat_template_kwargs":{"enable_thinking":false}}'` (the env
   loader already parses JSON values).
6. *(Optional, if it fits the sprint)* `ModelSettings.structured_output: "json_schema" | "json_object"
   | "none" = "json_schema"`. With the default, an HTTP 400/422 reply or a reply that cannot be parsed
   is retried once with `json_object`. With `none`, `response_format` is not sent and the answer is
   parsed by `extract_json_object`.

## Consequences
- Reasoning models work once thinking is turned off or the budget covers it, and a run that runs out of
  tokens says so plainly.
- A reply whose text only exists in `reasoning_content` is accepted. That is lenient on purpose:
  callers validate JSON answers with Pydantic anyway.
- `extra_body` is passed to the server without checks beyond the reserved keys. It goes only to the
  endpoint the user already configured, so it adds no new place data can be sent.
- Calls get larger budgets when `max_tokens` is raised. That is the intent; `timeout_seconds` must
  cover the budget (documented).
