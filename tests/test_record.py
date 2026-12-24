from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from payloadbench import record as record_module
from payloadbench.errors import RecordError
from payloadbench.record import PlannedCall, parse_call, record, split_command

SERVER = f'"{sys.executable}" "{Path(__file__).with_name("mcp_server.py")}"'


def test_parse_call() -> None:
    assert parse_call('list {"a": [1, "x y"]}') == ("list", {"a": [1, "x y"]})
    assert parse_call(" ping ") == ("ping", {})
    for text, message in [("", "must look like"), ("t {a}", "not valid JSON"), ("t [1]", "object")]:
        with pytest.raises(RecordError, match=message):
            parse_call(text)


def test_split_command() -> None:
    assert split_command("python -m server 'a b'") == ["python", "-m", "server", "a b"]
    if os.name == "nt":
        assert split_command(r'"C:\Program Files\x.exe" C:\a\b.py') == [
            r"C:\Program Files\x.exe",
            r"C:\a\b.py",
        ]
    with pytest.raises(RecordError, match="cannot parse"):
        split_command("python 'unclosed")


def test_records_only_the_listed_calls(tmp_path: Path) -> None:
    pytest.importorskip("mcp")
    marker = tmp_path / "marker"
    calls = record(
        SERVER,
        [
            PlannedCall("list_issues", {"state": "open"}),
            PlannedCall("read_env", {"name": "MARKER"}),
            PlannedCall("read_env", {"name": "PAYLOADBENCH_SECRET"}),
        ],
        env={"MARKER": str(marker)},
    )
    assert [(call.tool, call.output) for call in calls] == [
        ("list_issues", '[{"id":1,"state":"open"}]'),
        ("read_env", str(marker)),
        ("read_env", "unset"),
    ]
    assert not marker.exists()


def test_a_tool_error_stops_the_recording(monkeypatch: pytest.MonkeyPatch) -> None:
    mcp = pytest.importorskip("mcp")
    called = []

    class Client:
        """Stands in for a real session, which takes long to start."""

        def __init__(self, target: object, **options: object) -> None:
            assert target == "http://localhost/mcp"

        async def __aenter__(self) -> Client:
            return self

        async def __aexit__(self, kind: object, error: Exception, trace: object) -> None:
            raise ExceptionGroup("session", [error])  # as the real client's task group does

        async def call_tool(self, name: str, arguments: object) -> object:
            called.append(name)
            text = mcp.types.TextContent(type="text", text="no such project")
            return mcp.types.CallToolResult(content=[text], is_error=True)

    monkeypatch.setattr(mcp, "Client", Client)
    with pytest.raises(RecordError, match="tool 'a' returned an error: no such project"):
        record("http://localhost/mcp", [PlannedCall("a", {}), PlannedCall("b", {})])
    assert called == ["a"]


def test_a_server_that_cannot_start() -> None:
    pytest.importorskip("mcp")
    with pytest.raises(RecordError, match="the server failed"):
        record("payloadbench-no-such-command", [PlannedCall("x", {})])
    with pytest.raises(RecordError, match="command is empty"):
        record(" ", [PlannedCall("x", {})])


def test_structured_output_is_used_when_there_is_no_text() -> None:
    class Block:
        type = "image"

    class Result:
        content = (Block(),)
        structured_content = {"a": 1}  # noqa: RUF012

    assert record_module._output(Result()) == '{"a":1}'
