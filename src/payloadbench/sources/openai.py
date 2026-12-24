"""Conversations in the OpenAI ``messages`` format."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from pydantic import ValidationError

from payloadbench.errors import TraceError
from payloadbench.models import ToolCall
from payloadbench.payload import Json


class OpenAISource:
    """Reads ``{"messages": [...]}`` objects or bare message lists, one conversation each."""

    name = "openai"

    def matches(self, data: Json) -> bool:
        messages = _messages(data)
        return bool(messages) and all(isinstance(m, dict) and "role" in m for m in messages or [])

    def load(self, documents: Iterable[tuple[int, Json]]) -> Iterator[ToolCall]:
        # Request logs repeat the history in every request. A result counts as one call.
        seen: set[tuple[str, str, str]] = set()
        for line, data in documents:
            messages = _messages(data)
            if messages is None:
                raise TraceError('expected an object with "messages" or a list of messages', line)
            tools: dict[str, str] = {}
            for message in messages:
                if not isinstance(message, dict):
                    raise TraceError("a message is not an object", line)
                tools.update(_requested(message))
                if message.get("role") != "tool":
                    continue
                call_id = message.get("tool_call_id")
                if not isinstance(call_id, str) or call_id not in tools:
                    raise TraceError(
                        f"no assistant message requests the tool call with ID {call_id!r}", line
                    )
                key = (call_id, tools[call_id], _text(message.get("content"), line))
                if key in seen:
                    continue
                seen.add(key)
                try:
                    yield ToolCall(tool=key[1], output=key[2])
                except ValidationError as exc:
                    raise TraceError(f"tool name: {exc.errors()[0]['msg']}", line) from exc


def _messages(data: Json) -> list[Json] | None:
    messages = data.get("messages") if isinstance(data, dict) else data
    return messages if isinstance(messages, list) else None


def _requested(message: Json) -> Iterator[tuple[str, str]]:
    """The ID and tool name of every call an assistant message makes."""
    calls = message.get("tool_calls")
    for call in calls if isinstance(calls, list) else []:
        if not isinstance(call, dict):
            continue
        target = call.get("function") or call.get("custom")
        name = target.get("name") if isinstance(target, dict) else None
        if isinstance(call.get("id"), str) and isinstance(name, str):
            yield call["id"], name


def _text(content: Json, line: int) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = [part.get("text") for part in content if isinstance(part, dict)]
        return "".join(text for text in texts if isinstance(text, str))
    raise TraceError('a tool message has no text in "content"', line)
