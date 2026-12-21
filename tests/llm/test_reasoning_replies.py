"""Reasoning-model replies, token limits and extra_body (S-003, architecture §10.2)."""

import json
import logging
import traceback

import httpx
import pytest

from agentmem.config import ModelSettings
from agentmem.llm.base import (
    LLMError,
    LLMReplyError,
    LLMTokenLimitError,
    extract_json_object,
)
from agentmem.llm.openai_compat import OpenAICompatibleClient

KEY = "sk-reasoning-SECRET-456"
SCHEMA = {"type": "object"}


def make(payload, *, seen=None, **settings):
    def handler(request):
        if seen is not None:
            seen.append(json.loads(request.content))
        if isinstance(payload, bytes):
            return httpx.Response(200, content=payload)
        return httpx.Response(200, json=payload)

    settings.setdefault("base_url", "http://localhost:9000/v1")
    return OpenAICompatibleClient(
        ModelSettings(**settings), env={}, transport=httpx.MockTransport(handler)
    )


def completion(message, finish_reason="stop"):
    return {"choices": [{"message": message, "finish_reason": finish_reason}]}


def test_content_wins_over_reasoning_content():
    reply = completion({"role": "assistant", "content": "answer", "reasoning_content": "hmm"})
    assert make(reply).complete("hi") == "answer"


def test_think_block_is_removed_before_json_parsing():
    reply = completion({"content": '<think>let me\nthink {"x": 2}</think>{"a": 1}'})
    assert make(reply).complete_json("hi", SCHEMA) == {"a": 1}


@pytest.mark.parametrize("content", [None, "", "  <think>only thinking</think> "])
def test_reasoning_content_is_used_when_content_is_empty(content):
    reply = completion({"content": content, "reasoning_content": "from reasoning"})
    assert make(reply).complete("hi") == "from reasoning"


def test_reasoning_content_is_used_when_content_key_is_missing():
    reply = completion({"reasoning_content": "from reasoning"})
    assert make(reply).complete("hi") == "from reasoning"


def test_length_with_no_content_key_raises_token_limit_naming_max_tokens():
    reply = completion({"role": "assistant", "reasoning_content": "thinking..."}, "length")
    with pytest.raises(LLMTokenLimitError, match=r"max_tokens \(300\)"):
        make(reply, max_tokens=300).complete("hi")
    with pytest.raises(LLMTokenLimitError, match="max_tokens"):
        make(reply).complete_json("hi", SCHEMA)


def test_length_with_empty_content_does_not_fall_back_to_reasoning():
    reply = completion({"content": "", "reasoning_content": "partial thoughts"}, "length")
    with pytest.raises(LLMTokenLimitError):
        make(reply).complete("hi")


def test_length_with_truncated_json_is_a_token_limit_error_for_complete_json():
    reply = completion({"content": '{"a": [1, 2'}, "length")
    with pytest.raises(LLMTokenLimitError, match="max_tokens"):
        make(reply).complete_json("hi", SCHEMA)


def test_length_with_text_returns_text_and_warns_for_complete(caplog):
    reply = completion({"content": "half an ans"}, "length")
    with caplog.at_level(logging.WARNING, logger="agentmem.llm.openai_compat"):
        assert make(reply).complete("hi") == "half an ans"
    assert "max_tokens" in caplog.text


def test_complete_json_keeps_a_complete_object_even_at_length():
    reply = completion({"content": '{"a": 1}'}, "length")
    assert make(reply).complete_json("hi", SCHEMA) == {"a": 1}


@pytest.mark.parametrize(
    "content",
    [
        '```json\n{"a": 1}\n```',
        'Sure! Here you go:\n{"a": 1}',
        'Result: {"a": 1} hope that helps',
    ],
)
def test_json_in_a_fence_or_after_prose_is_extracted(content):
    assert make(completion({"content": content})).complete_json("hi", SCHEMA) == {"a": 1}


def test_unparseable_text_is_a_reply_error_not_a_token_limit():
    with pytest.raises(LLMReplyError):
        make(completion({"content": "no json here"})).complete_json("hi", SCHEMA)


@pytest.mark.parametrize(
    ("payload", "part"),
    [
        ({"id": "x"}, "no choices"),
        ({"choices": []}, "no choices"),
        ({"choices": [{"finish_reason": "stop"}]}, "no message"),
        ({"choices": ["junk"]}, "no message"),
        (b"<html>SECRET-BODY sk-reasoning-SECRET-456</html>", "not JSON"),
        (b"[1, 2]", "no choices"),
        (completion({"role": "assistant"}, "weird-value"), r"finish_reason=other"),
        (completion({"content": 5}), r"finish_reason=stop"),
    ],
)
def test_malformed_replies_name_the_missing_part_and_leak_nothing(payload, part):
    client = make(payload, api_key=KEY, base_url="https://example.com/v1")
    with pytest.raises(LLMError, match=part) as caught:
        client.complete("hi")
    text = "".join(traceback.format_exception(caught.value))
    assert KEY not in text
    assert "SECRET-BODY" not in text
    assert "weird-value" not in text


def test_configured_max_tokens_is_a_floor_for_call_sites():
    seen = []
    client = make(completion({"content": "ok"}), seen=seen, max_tokens=8192)
    client.complete("hi", max_tokens=512)
    assert seen[0]["max_tokens"] == 8192


def test_call_site_asking_for_more_sends_its_own_value():
    seen = []
    make(completion({"content": "ok"}), seen=seen, max_tokens=8192).complete("hi", max_tokens=9000)
    assert seen[0]["max_tokens"] == 9000


def test_no_call_site_value_sends_the_configured_budget():
    seen = []
    make(completion({"content": "ok"}), seen=seen, max_tokens=700).complete("hi")
    assert seen[0]["max_tokens"] == 700


def test_extra_body_is_sent_and_cannot_override_client_keys():
    seen = []
    client = make(
        completion({"content": '{"a": 1}'}),
        seen=seen,
        model="real-model",
        extra_body={"chat_template_kwargs": {"enable_thinking": False}, "top_k": 5},
    )
    # The config validator rejects reserved keys; bypass it to prove the client still wins.
    client._extra_body["model"] = "evil"
    client._extra_body["response_format"] = {"type": "text"}
    client.complete_json("hi", SCHEMA)
    body = seen[0]
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["top_k"] == 5
    assert body["model"] == "real-model"
    assert body["response_format"]["type"] == "json_schema"


def test_extract_json_object_unit():
    assert extract_json_object('{"a": 1}') == {"a": 1}
    assert extract_json_object('```\n{"a": {"b": 2}}\n```') == {"a": {"b": 2}}
    assert extract_json_object('{"a": 1} then {"b": 2}') == {"b": 2}
    assert extract_json_object('text {"a": "}"} end') == {"a": "}"}
    for bad in ["", "[1]", "{broken", "no object"]:
        with pytest.raises(LLMReplyError):
            extract_json_object(bad)
