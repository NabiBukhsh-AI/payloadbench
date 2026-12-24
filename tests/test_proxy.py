from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from payloadbench.errors import RecordError
from payloadbench.models import ToolCall
from payloadbench.proxy import Lines, Recorder, proxy
from payloadbench.sources import load_traces

# Answers every request with its own parameters, except that the tool "bad" fails. The blank line
# and the odd spacing must reach the client unchanged.
SERVER = """
import json, sys
for line in sys.stdin.buffer:
    request = json.loads(line)
    name = request["params"]["name"]
    result = {"content": [{"type": "text", "text": json.dumps(request["params"])}]}
    if name == "bad":
        result["isError"] = True
    reply = {"jsonrpc": "2.0",  "id": request["id"], "result": result}
    sys.stdout.buffer.write(json.dumps(reply, separators=(", ", " : ")).encode() + b"\\n\\n")
    sys.stdout.buffer.flush()
sys.exit(3)
"""


@pytest.fixture(autouse=True)
def patient(monkeypatch: pytest.MonkeyPatch) -> None:
    """These clients hang up at once, and a busy machine can need seconds to start the server."""
    monkeypatch.setattr("payloadbench.proxy._GRACE", 60)


def line(**message: Any) -> bytes:
    return json.dumps({"jsonrpc": "2.0", **message}).encode()


def request(key: Any, tool: str) -> bytes:
    return line(id=key, method="tools/call", params={"name": tool, "arguments": {"q": "é"}})


def result(key: Any, *texts: str, **extra: Any) -> bytes:
    content = [{"type": "text", "text": text} for text in texts]
    return line(id=key, result={"content": content, **extra})


def recorded(*steps: tuple[str, bytes]) -> list[tuple[str, str]]:
    saved: list[ToolCall] = []
    recorder = Recorder(saved.append)
    for side, data in steps:
        (recorder.from_client if side == "client" else recorder.from_server)(data)
    return [(call.tool, call.output) for call in saved]


def test_lines_are_put_back_together() -> None:
    lines = Lines()
    assert [list(lines.feed(chunk)) for chunk in (b"a", b"b\nc\n", b"d", b"\n")] == [
        [],
        [b"ab", b"c"],
        [],
        [b"d"],
    ]


def test_results_are_paired_with_their_calls() -> None:
    assert recorded(
        ("client", request(1, "a")),
        ("client", request("1", "b")),
        ("server", result("1", "for b")),
        ("server", result(1, "one", "two")),
        ("server", result(1, "a repeated answer")),
    ) == [("b", "for b"), ("a", "one\ntwo")]


def test_batches_and_structured_results() -> None:
    batch = b"[" + request(1, "a") + b"," + request(2, "b") + b"]"
    assert recorded(
        ("client", batch),
        ("server", result(1, structuredContent={"n": 1})),
        ("server", result(2, "text wins", structuredContent={"n": 1})),
    ) == [("a", '{"n":1}'), ("b", "text wins")]


@pytest.mark.parametrize(
    "reply",
    [
        result(1, "no such project", isError=True),
        line(id=1, error={"code": -32602, "message": "x"}),
        line(id=1, method="sampling/createMessage", params={}),  # the server's own request
        line(id=2, result={"content": [{"type": "text", "text": "not a tool call"}]}),
        line(id=1, result={"content": "wrong"}),
        line(id=1, result=None),
        result(1, structuredContent={"n": float("nan")}),
        b"log message",
        b"\xff",
        b"[" * 100_000,
        b"3",
    ],
    ids=lambda value: repr(value)[:30],
)
def test_nothing_else_is_recorded(reply: bytes) -> None:
    assert recorded(("client", request(1, "a")), ("server", reply)) == []


def test_unusable_requests_are_ignored() -> None:
    bad = [request(None, "a"), request(1, "\x1b[31m"), line(id=1, method="tools/call", params=[])]
    assert recorded(*(("client", data) for data in bad), ("server", result(1, "x"))) == []


def run(out: Path, *lines: bytes, command: list[str] | None = None) -> tuple[int, int, bytes]:
    read, write = os.pipe()
    os.write(write, b"".join(data + b"\n" for data in lines))
    os.close(write)
    client = io.BytesIO()
    try:
        code, count = proxy(
            command or [sys.executable, "-c", SERVER], out, client_input=read, client_output=client
        )
    finally:
        os.close(read)
    return code, count, client.getvalue()


def test_traffic_is_unchanged_and_results_are_appended(tmp_path: Path) -> None:
    out = tmp_path / "traces.jsonl"
    out.write_text('{"tool":"old","output":"kept"}\n', encoding="utf-8")
    code, count, client = run(out, request(1, "a"), request(2, "bad"))
    assert (code, count) == (3, 1)
    assert client.count(b"\n\n") == 2
    assert client.startswith(b'{"jsonrpc" : "2.0", "id" : 1, ')
    assert [(call.tool, call.output) for call in load_traces(out)] == [
        ("old", "kept"),
        ("a", '{"name": "a", "arguments": {"q": "\\u00e9"}}'),
    ]


def test_a_server_that_ignores_the_end_of_its_input_is_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("payloadbench.proxy._GRACE", 0.1)
    stubborn = [sys.executable, "-c", "import time; time.sleep(60)"]
    code, count, client = run(tmp_path / "t.jsonl", command=stubborn)
    assert code != 0
    assert (count, client) == (0, b"")


def test_a_client_that_disconnects_ends_the_session(tmp_path: Path) -> None:
    class Gone(io.BytesIO):
        def write(self, data: Any) -> int:
            raise BrokenPipeError

    read, write = os.pipe()  # stays open, as when only one direction breaks
    os.write(write, request(1, "a") + b"\n")
    try:
        command = [sys.executable, "-c", SERVER]
        _, count = proxy(command, tmp_path / "t.jsonl", client_input=read, client_output=Gone())
    finally:
        os.close(write)
    assert count == 0


def test_a_full_disk_does_not_stop_the_traffic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def fail(call: ToolCall) -> str:
        raise OSError("no space left")

    monkeypatch.setattr("payloadbench.proxy.to_line", fail)
    _, count, client = run(tmp_path / "t.jsonl", request(1, "a"), request(2, "b"))
    assert (count, client.count(b"\n\n")) == (0, 2)
    assert caplog.messages == ["Recording stopped, but the server keeps running. no space left"]


def test_a_command_that_cannot_start(tmp_path: Path) -> None:
    with pytest.raises(RecordError, match="cannot start 'payloadbench-no-such-command'"):
        run(tmp_path / "t.jsonl", command=["payloadbench-no-such-command"])
