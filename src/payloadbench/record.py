"""Captures real tool outputs from an MCP server. Needs the ``mcp`` extra."""

from __future__ import annotations

import asyncio
import json
import os
import shlex
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

from payloadbench.errors import RecordError
from payloadbench.models import ToolCall
from payloadbench.payload import dumps


class PlannedCall(NamedTuple):
    tool: str
    arguments: dict[str, Any]


def parse_call(text: str) -> PlannedCall:
    """Parse ``TOOL {"arg": 1}``. The arguments may be left out."""
    tool, _, arguments = text.strip().partition(" ")
    if not tool:
        raise RecordError('a call must look like: TOOL {"arg": 1}')
    try:
        parsed = json.loads(arguments) if arguments.strip() else {}
    except ValueError as exc:
        raise RecordError(f"call to {tool!r}: arguments are not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise RecordError(f"call to {tool!r}: arguments must be a JSON object")
    return PlannedCall(tool, parsed)


def split_command(command: str) -> list[str]:
    """Split a command line, leaving Windows path separators alone."""
    try:
        if os.name != "nt":
            return shlex.split(command)
        parts = shlex.split(command, posix=False)
    except ValueError as exc:
        raise RecordError(f"cannot parse the server command: {exc}") from exc
    return [p[1:-1] if len(p) > 1 and p[0] == p[-1] and p[0] in "\"'" else p for p in parts]


def record(
    server: str,
    calls: Sequence[PlannedCall],
    *,
    env: Mapping[str, str] | None = None,
    timeout: float = 60,
) -> list[ToolCall]:
    """Run exactly ``calls``, in order, and return what a model would have seen.

    ``server`` is a command to start, or the URL of a running server. Nothing else is ever
    called, because tools can have side effects.
    """
    return asyncio.run(record_async(server, calls, env=env, timeout=timeout))


async def record_async(
    server: str,
    calls: Sequence[PlannedCall],
    *,
    env: Mapping[str, str] | None = None,
    timeout: float = 60,
) -> list[ToolCall]:
    """Like :func:`record`, for programs that already run an event loop."""
    try:
        from mcp import Client, StdioServerParameters
    except ImportError as exc:
        raise RecordError("recording needs an extra: pip install 'payloadbench[mcp]'") from exc

    target: Any = server
    if not server.startswith(("http://", "https://")):
        command = split_command(server)
        if not command:
            raise RecordError("the server command is empty")
        target = StdioServerParameters(command=command[0], args=command[1:], env=dict(env or {}))

    recorded = []
    try:
        async with Client(target, read_timeout_seconds=timeout) as client:
            for call in calls:
                result = await client.call_tool(call.tool, call.arguments)
                output = _output(result)
                if result.is_error:
                    # Recording an error would make a broken tool look like a small one.
                    raise RecordError(f"tool {call.tool!r} returned an error: {output[:300]}")
                recorded.append(ToolCall(tool=call.tool, output=output))
        return recorded
    except BaseExceptionGroup as group:
        cause = _first(group)
        if isinstance(cause, RecordError):
            raise cause from None
        if not isinstance(cause, Exception):
            raise
        raise RecordError(f"the server failed: {type(cause).__name__}: {cause}") from group
    except RecordError:
        raise
    except Exception as exc:
        raise RecordError(f"the server failed: {type(exc).__name__}: {exc}") from exc


def _first(error: BaseException) -> BaseException:
    while isinstance(error, BaseExceptionGroup):
        error = error.exceptions[0]
    return error


def _output(result: Any) -> str:
    texts = [block.text for block in result.content if block.type == "text"]
    return shown_text(texts, result.structured_content)


def shown_text(texts: Sequence[str], structured: Any) -> str:
    """The text blocks a client shows the model, or the structured result if there are none."""
    if not texts and structured is not None:
        return dumps(structured)
    return "\n".join(texts)
