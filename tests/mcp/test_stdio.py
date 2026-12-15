import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).with_name("stdio_stub_server.py")


def _msg(id_: int | None, method: str, params: dict | None = None) -> str:
    body: dict = {"jsonrpc": "2.0", "method": method, "params": params or {}}
    if id_ is not None:
        body["id"] = id_
    return json.dumps(body) + "\n"


@pytest.mark.integration
def test_stdio_round_trip_writes_only_protocol_json_to_stdout() -> None:
    proc = subprocess.Popen(
        [sys.executable, str(SCRIPT)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin and proc.stdout and proc.stderr
    seen: list[dict] = []

    def request(id_: int, method: str, params: dict | None = None) -> dict:
        proc.stdin.write(_msg(id_, method, params))  # type: ignore[union-attr]
        proc.stdin.flush()  # type: ignore[union-attr]
        line = proc.stdout.readline()  # type: ignore[union-attr]
        message = json.loads(line)  # every stdout line must be protocol JSON
        assert message.get("jsonrpc") == "2.0"
        assert message["id"] == id_
        seen.append(message)
        return message

    def search(id_: int, query: str) -> dict:
        return request(id_, "tools/call", {"name": "search_memory", "arguments": {"query": query}})

    try:
        request(
            1,
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "0"},
            },
        )
        proc.stdin.write(_msg(None, "notifications/initialized"))
        proc.stdin.flush()
        tools = request(2, "tools/list")["result"]["tools"]
        assert {t["name"] for t in tools} == {
            "search_memory",
            "add_observation",
            "inspect_timeline",
        }
        ok = search(3, "hello")["result"]
        assert ok["isError"] is False
        assert ok["structuredContent"]["snippets"][0]["text"] == "hello"
        obs = request(
            4, "tools/call", {"name": "add_observation", "arguments": {"text": "Ada joined"}}
        )["result"]
        assert obs["isError"] is False
        assert obs["structuredContent"]["observation_id"] == "obs_1"
        tl = request(
            5, "tools/call", {"name": "inspect_timeline", "arguments": {"subject": "Ada"}}
        )["result"]
        assert tl["isError"] is False
        assert tl["structuredContent"]["subject"] == "Ada"
        assert search(6, "")["result"]["isError"] is True
        boom = search(7, "__raise__")["result"]
        assert boom["isError"] is True
        assert "secret stdio failure" not in json.dumps(boom)
        assert search(8, "again")["result"]["isError"] is False  # still serving
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        rest = proc.stdout.read()
        stderr = proc.stderr.read()
        proc.stdout.close()
        proc.stderr.close()
    assert rest.strip() == ""  # nothing but the replies read above
    assert "stray diagnostic" in stderr
    assert "searching for hello" in stderr
    assert "secret stdio failure" in stderr
