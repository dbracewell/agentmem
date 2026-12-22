"""Token and call counting (S-043, ADR-0017 §3)."""

import json

import httpx
import pytest

from agentmem.config import ModelSettings
from agentmem.llm.base import LLMError, LLMTokenLimitError
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.openai_compat import OpenAICompatibleClient
from agentmem.llm.routing import ModelRouter, TaskClass
from agentmem.llm.usage import Usage

KEY = "sk-usage-SECRET-123"
USAGE = {
    "prompt_tokens": 10,
    "completion_tokens": 5,
    "completion_tokens_details": {"reasoning_tokens": 3},
    "prompt_tokens_details": {"cached_tokens": 4},
}


def completion(content="ok", finish="stop", **top):
    return {"choices": [{"message": {"content": content}, "finish_reason": finish}], **top}


def make(*responses, **settings):
    queue = list(responses)

    def handler(request):
        status, body = queue.pop(0)
        # json.dumps escapes to ASCII, so a lone surrogate can be sent as a server would.
        return httpx.Response(status, content=json.dumps(body).encode())

    return OpenAICompatibleClient(
        ModelSettings(**settings), env={}, transport=httpx.MockTransport(handler)
    )


def test_tokens_and_model_names_add_up():
    llm = make((200, completion(usage=USAGE, model="m-1")), (200, completion(usage=USAGE)))
    llm.complete("a")
    before = llm.usage()
    llm.complete("b")
    after = llm.usage()

    assert before == Usage(1, 0, 10, 5, 3, 4, 0, {"m-1": 1})
    assert after == Usage(2, 0, 20, 10, 6, 8, 0, {"m-1": 1})
    assert after.models == ("m-1",)
    assert after - before == Usage(1, 0, 10, 5, 3, 4, 0)
    assert before + (after - before) == after


def test_usage_is_a_copy():
    llm = make((200, completion(model="m")))
    llm.complete("a")
    copy = llm.usage()
    copy.model_replies["other"] = 1  # type: ignore[index]
    assert llm.usage().models == ("m",)


@pytest.mark.parametrize(
    "usage",
    [
        None,
        "lots",
        {},
        {"prompt_tokens": 1},
        {"prompt_tokens": -1, "completion_tokens": 1},
        {"prompt_tokens": True, "completion_tokens": 1},
        {"prompt_tokens": "1", "completion_tokens": 1},
    ],
)
def test_reply_without_usage_is_accepted(usage):
    llm = make((200, completion(usage=usage)))
    assert llm.complete("a") == "ok"
    assert llm.usage() == Usage(calls=1, calls_without_usage=1)


def test_failed_calls_are_counted():
    llm = make((500, {}), (429, {}), rate_limit_retries=0)
    for _ in range(2):
        with pytest.raises(LLMError):
            llm.complete("a")
    assert llm.usage() == Usage(calls=2, failed_calls=2)


def test_retried_429_is_one_call():
    llm = make((429, {}), (200, completion(usage=USAGE)))
    llm.complete("a")
    assert (llm.usage().calls, llm.usage().failed_calls) == (1, 0)


def test_tokens_of_an_unusable_reply_are_counted():
    llm = make((200, completion("", "length", usage=USAGE)))
    with pytest.raises(LLMTokenLimitError):
        llm.complete("a")
    assert llm.usage() == Usage(1, 1, 10, 5, 3, 4)


def test_model_name_is_cleaned_capped_and_never_the_key():
    llm = make(
        (200, completion(model="a\n\x1b\ud800b" + "x" * 200)),
        (200, completion(model=f"echo {KEY}")),
        (200, completion(model=7)),
        api_key=KEY,
    )
    for _ in range(3):
        llm.complete("a")
    assert llm.usage().models == ("ab" + "x" * 98,)


def test_number_of_model_names_is_bounded():
    llm = make(*[(200, completion(model=f"m{i}")) for i in range(30)])
    for _ in range(30):
        llm.complete("a")
    assert len(llm.usage().models) == 16
    assert llm.usage().calls == 30


def test_router_reports_usage_per_task():
    counting = make((200, completion(usage=USAGE)))
    small = {
        TaskClass.EXTRACTION: counting,
        TaskClass.GARDENER: ScriptedLLM(),
        TaskClass.SYNTHESIS: ScriptedLLM(),
    }
    router = ModelRouter(small=small)
    counting.complete("a")
    usage = router.usage()
    assert set(usage) == {"extraction", "gardener", "synthesis"}
    assert usage["extraction"].prompt_tokens == 10
    assert usage["gardener"] == Usage()
