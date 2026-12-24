"""Records live tool outputs by sitting between an MCP client and a stdio server.

Bytes are passed on unchanged and as they arrive. Recording only looks at them, so nothing it does
wrong can alter or stop the traffic.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import shutil
import subprocess
import threading
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import IO, Any

from payloadbench.errors import RecordError
from payloadbench.models import ToolCall
from payloadbench.record import shown_text
from payloadbench.sources.native import to_line

_CHUNK = 65536
_GRACE = 1.5
"""Seconds a server gets to exit once its input is closed. Clients give up after about 2."""
_log = logging.getLogger(__name__)  # unconfigured, warnings go to stderr


class Lines:
    """Puts complete lines back together from chunks."""

    def __init__(self) -> None:
        self._parts: list[bytes] = []

    def feed(self, chunk: bytes) -> Iterator[bytes]:
        head, *rest = chunk.split(b"\n")
        self._parts.append(head)
        for part in rest:
            yield b"".join(self._parts)
            self._parts = [part]


class Recorder:
    """Pairs tool calls with their results in a JSON-RPC session."""

    def __init__(self, save: Callable[[ToolCall], None]) -> None:
        self._save = save
        self._tools: dict[str | int, str] = {}

    def from_client(self, line: bytes) -> None:
        for message in _messages(line):
            params = message.get("params")
            if message.get("method") != "tools/call" or not isinstance(params, dict):
                continue
            key, tool = message.get("id"), params.get("name")
            if isinstance(key, (str, int)) and isinstance(tool, str):
                self._tools[key] = tool

    def from_server(self, line: bytes) -> None:
        for message in _messages(line):
            key = message.get("id")
            # The server numbers its own requests, which can use the same IDs.
            if "method" in message or not isinstance(key, (str, int)) or key not in self._tools:
                continue
            tool = self._tools.pop(key)
            result = message.get("result")
            if not isinstance(result, dict) or result.get("isError"):
                continue  # as in `record`, an error would look like a small output
            if isinstance(content := result.get("content"), list):
                texts = [
                    block["text"]
                    for block in content
                    if isinstance(block, dict)
                    and block.get("type") == "text"
                    and isinstance(block.get("text"), str)
                ]
                with contextlib.suppress(ValueError):  # a name or value that cannot be saved
                    output = shown_text(texts, result.get("structuredContent"))
                    self._save(ToolCall(tool=tool, output=output))


def _messages(line: bytes) -> list[dict[str, Any]]:
    try:
        data = json.loads(line)
    except (ValueError, RecursionError):
        return []
    # Older protocol versions allow several messages in one line.
    return [m for m in (data if isinstance(data, list) else [data]) if isinstance(m, dict)]


def proxy(
    command: Sequence[str], out: Path, *, client_input: int, client_output: IO[bytes]
) -> tuple[int, int]:
    """Run a server for the client on the other end, appending each tool result to ``out``.

    ``client_input`` is a file descriptor, so that a read returns as soon as anything arrives.
    Returns the server's exit code and the number of calls recorded.
    """
    count = 0
    working = True

    with out.open("a", encoding="utf-8", newline="\n") as file:

        def save(call: ToolCall) -> None:
            nonlocal count, working
            if not working:
                return
            try:
                file.write(to_line(call))
                file.flush()
                count += 1
            except OSError as exc:
                working = False
                _log.warning("Recording stopped, but the server keeps running. %s", exc)

        recorder = Recorder(save)
        # On Windows, commands such as npx are scripts that are only found by their full path.
        program = shutil.which(command[0]) or command[0]
        try:
            server = subprocess.Popen(
                [program, *command[1:]], stdin=subprocess.PIPE, stdout=subprocess.PIPE
            )
        except OSError as exc:
            raise RecordError(f"cannot start {command[0]!r}: {exc.strerror or exc}") from exc
        assert server.stdin
        assert server.stdout
        to_server, from_server = server.stdin, server.stdout

        def forward_requests() -> None:
            lines = Lines()
            with contextlib.suppress(OSError):  # one side is gone, which ends the session
                while chunk := os.read(client_input, _CHUNK):
                    for line in lines.feed(chunk):
                        recorder.from_client(line)  # first, or the reply could overtake it
                    to_server.write(chunk)
                    to_server.flush()
            with contextlib.suppress(OSError):
                to_server.close()
            try:
                server.wait(_GRACE)
            except subprocess.TimeoutExpired:
                server.terminate()

        # A daemon, because a read from a client that stays connected cannot be interrupted.
        threading.Thread(target=forward_requests, daemon=True).start()
        lines = Lines()
        try:
            while chunk := from_server.read1(_CHUNK):  # type: ignore[attr-defined]
                client_output.write(chunk)
                client_output.flush()
                for line in lines.feed(chunk):
                    recorder.from_server(line)
        except OSError:
            server.terminate()  # the client is gone
        from_server.close()
        return server.wait(), count
