import http.server
import json
import threading

import httpx
import pytest

from agentmem.config import ModelSettings, _is_loopback
from agentmem.llm.openai_compat import OpenAICompatibleClient
from agentmem.netutil import is_loopback_host


@pytest.mark.parametrize(
    "host",
    [
        "localhost",
        "127.0.0.1",
        "127.0.0.2",
        "[::1]",
        "[0:0:0:0:0:0:0:1]",
        "[::ffff:127.0.0.1]",
        "example.com",
    ],
)
def test_client_and_config_agree(host: str) -> None:
    base_url = f"http://{host}:8080/v1"
    client = OpenAICompatibleClient(ModelSettings(base_url=base_url), env={})
    try:
        assert client._http._trust_env is (not _is_loopback(base_url))
    finally:
        client._http.close()


@pytest.mark.parametrize(
    "host",
    [
        "localhost",
        "LOCALHOST",
        "localhost.",
        "127.0.0.1",
        "127.0.0.2",
        "127.255.255.254",
        "[::1]",
        "[0:0:0:0:0:0:0:1]",
        "[::ffff:127.0.0.1]",
        "[::FFFF:127.9.9.9]",
    ],
)
def test_every_loopback_form_disables_trust_env(host: str) -> None:
    """Every host form the helper (and so config) accepts must disable trust_env."""
    assert is_loopback_host(host), host
    base_url = f"http://{host}:8080/v1"
    assert _is_loopback(base_url), base_url
    client = OpenAICompatibleClient(ModelSettings(base_url=base_url), env={})
    try:
        assert client._http._trust_env is False
    finally:
        client._http.close()


def test_loopback_requests_bypass_proxy_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Transport-level: with proxy env set, loopback requests go to the loopback transport."""
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    body = json.dumps({"choices": [{"message": {"content": "hi"}}]}).encode()

    def serve(hits: list[str]) -> http.server.HTTPServer:
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                hits.append(self.path)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: object) -> None:
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server

    target_hits: list[str] = []
    proxy_hits: list[str] = []
    target, proxy = serve(target_hits), serve(proxy_hits)
    try:
        for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
            monkeypatch.setenv(name, f"http://127.0.0.1:{proxy.server_port}")

        def complete(base_url: str) -> None:
            client = OpenAICompatibleClient(ModelSettings(base_url=base_url), env={})
            try:
                assert client.complete("hello") == "hi"
            finally:
                client._http.close()

        # Loopback goes straight to the target, never through the proxy from the environment.
        complete(f"http://127.0.0.1:{target.server_port}/v1")
        assert target_hits == ["/v1/chat/completions"]
        assert proxy_hits == []
        # Control: a non-loopback host does honour the proxy env, so the check can fail.
        complete("http://example.invalid:8080/v1")
        assert proxy_hits == ["http://example.invalid:8080/v1/chat/completions"]
        assert len(target_hits) == 1
    finally:
        for server in (target, proxy):
            server.shutdown()
            server.server_close()


def test_loopback_alias_disables_trust_env() -> None:
    client = OpenAICompatibleClient(ModelSettings(base_url="http://127.0.0.2:8080/v1"), env={})
    try:
        assert client._http._trust_env is False
    finally:
        client._http.close()
    assert isinstance(client._http, httpx.Client)


@pytest.mark.parametrize(
    "host",
    [
        "LOCALHOST",
        "localhost.",
        "127.255.255.254",
        "[::ffff:127.9.9.9]",
        "localhost.evil.com",
        "169.254.1.1",
        "[::ffff:10.0.0.1]",
    ],
)
def test_agreement_on_more_hosts(host: str) -> None:
    """Whatever the config check accepts as loopback, the client must not proxy around."""
    base_url = f"http://{host}:8080/v1"
    settings = ModelSettings(base_url=base_url)
    loopback = _is_loopback(settings.base_url)
    client = OpenAICompatibleClient(settings, env={})
    try:
        assert client._http._trust_env is (not loopback)
        if loopback:
            assert client._http._trust_env is False
    finally:
        client._http.close()
