import json

import pytest

from agentmem.config import ModelSettings, Settings, model_endpoints

EXPECTED_FIELDS = {
    "host",
    "model",
    "timeout_seconds",
    "max_tokens",
    "max_tokens_field",
    "send_temperature",
    "extra_body_keys",
}


@pytest.mark.parametrize(
    ("base_url", "expected_host"),
    [
        ("http://[::1]:8080/v1/chat?token=q#frag", "[::1]:8080"),
        ("http://[::1]/v1/chat", "[::1]"),
        ("https://api.example.com/v1/chat?k=v", "api.example.com"),
        ("http://127.0.0.1:9001/v1", "127.0.0.1:9001"),
    ],
)
def test_model_endpoints_formats_host_without_scheme_path_query_or_fragment(
    base_url: str, expected_host: str
) -> None:
    settings = Settings.model_validate(
        {
            "models": {
                "extraction": {
                    "base_url": base_url,
                    "api_key": "sk-SECRET",
                    "api_key_env": "MY_SECRET_ENV",
                }
            }
        }
    )
    endpoints = model_endpoints(settings)
    assert endpoints["extraction"]["host"] == expected_host
    assert set(endpoints["extraction"]) == EXPECTED_FIELDS
    dumped = json.dumps(endpoints)
    for leaked in ("sk-SECRET", "MY_SECRET_ENV", "http", "/v1", "token=", "k=v", "#frag"):
        assert leaked not in dumped


def test_model_endpoints_strips_userinfo_even_if_validation_bypassed() -> None:
    # _check_base_url rejects userinfo, so use model_construct to verify defense in depth.
    model = ModelSettings.model_construct(
        base_url="https://alice:SUPERSECRET@models.example:8443/v1/sub?api_key=QSECRET#frag",
        model="m",
        api_key=None,
        api_key_env=None,
        timeout_seconds=30.0,
        max_tokens=2048,
        temperature=0.0,
        max_tokens_field="max_completion_tokens",
        send_temperature=False,
        extra_body={"zeta": "V1", "alpha": {"nested": "V2"}},
    )
    settings = Settings()
    settings.models = settings.models.model_copy(update={"extraction": model})
    entry = model_endpoints(settings)["extraction"]
    assert entry == {
        "host": "models.example:8443",
        "model": "m",
        "timeout_seconds": 30.0,
        "max_tokens": 2048,
        "max_tokens_field": "max_completion_tokens",
        "send_temperature": False,
        "extra_body_keys": ["alpha", "zeta"],
    }
    dumped = json.dumps(entry)
    for leaked in ("alice", "SUPERSECRET", "QSECRET", "/v1", "#frag", "V1", "V2", "nested"):
        assert leaked not in dumped


def test_model_endpoints_empty_extra_body_and_all_tasks_fields() -> None:
    settings = Settings.model_validate(
        {
            "models": {
                "extraction": {"model": "e", "extra_body": {}},
                "frontier": {"model": "f", "base_url": "https://frontier.example/v1"},
            }
        }
    )
    endpoints = model_endpoints(settings)
    assert list(endpoints) == ["extraction", "gardener", "synthesis", "judge", "frontier"]
    for task, entry in endpoints.items():
        assert set(entry) == EXPECTED_FIELDS, f"unexpected keys for {task}"
        assert entry["extra_body_keys"] == []
