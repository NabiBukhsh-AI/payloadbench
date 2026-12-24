"""The native format: one ``{"tool": ..., "output": ...}`` object per line."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from pydantic import ValidationError

from payloadbench.errors import TraceError
from payloadbench.models import ToolCall
from payloadbench.payload import Json, dumps


def output_text(value: Json) -> str:
    """The text a model saw: strings are exact, structures are written as compact JSON."""
    return value if isinstance(value, str) else dumps(value)


def to_line(call: ToolCall) -> str:
    """One line of a trace file."""
    return dumps(call.model_dump(exclude_defaults=True)) + "\n"


class NativeSource:
    name = "native"

    def matches(self, data: Json) -> bool:
        return isinstance(data, dict) and "tool" in data and "output" in data

    def load(self, documents: Iterable[tuple[int, Json]]) -> Iterator[ToolCall]:
        for line, data in documents:
            if not isinstance(data, dict) or not {"tool", "output"} <= data.keys():
                raise TraceError('expected an object with "tool" and "output"', line)
            if not isinstance(data["output"], (str, dict, list)):
                raise TraceError('"output" must be a string, an object or an array', line)
            try:
                yield ToolCall(
                    tool=data["tool"],
                    output=output_text(data["output"]),
                    synthetic=data.get("synthetic") is True,
                )
            except ValidationError as exc:
                raise TraceError(f'"tool": {exc.errors()[0]["msg"]}', line) from exc
