"""OpenTelemetry spans in OTLP JSON, following the GenAI semantic conventions."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from pydantic import ValidationError

from payloadbench.errors import TraceError
from payloadbench.models import ToolCall
from payloadbench.payload import Json
from payloadbench.sources.native import output_text

TOOL_NAME = "gen_ai.tool.name"
TOOL_RESULT = "gen_ai.tool.call.result"


class OtlpSource:
    name = "otlp"

    def matches(self, data: Json) -> bool:
        return isinstance(data, dict) and "resourceSpans" in data

    def load(self, documents: Iterable[tuple[int, Json]]) -> Iterator[ToolCall]:
        found = without_result = 0
        for line, data in documents:
            try:
                for attributes in _spans(data):
                    if TOOL_NAME not in attributes:
                        continue
                    if TOOL_RESULT not in attributes:
                        without_result += 1
                        continue
                    found += 1
                    output = output_text(_result(attributes[TOOL_RESULT]))
                    yield ToolCall(tool=attributes[TOOL_NAME], output=output)
            except ValidationError as exc:
                raise TraceError(f"{TOOL_NAME}: {exc.errors()[0]['msg']}", line) from exc
            except (AttributeError, LookupError, TypeError, ValueError) as exc:
                raise TraceError(f"malformed OTLP JSON: {exc!r}", line) from exc
        if without_result and not found:
            raise TraceError(
                f"{without_result} tool spans have no {TOOL_RESULT}. Recording it is opt-in: "
                "turn on content capture in your instrumentation"
            )


def _spans(data: Json) -> Iterator[dict[str, Json]]:
    """The attributes of every span."""
    for resource in data["resourceSpans"]:
        for scope in resource.get("scopeSpans", []):
            for span in scope.get("spans", []):
                yield {a["key"]: _value(a["value"]) for a in span.get("attributes", [])}


def _value(value: Json) -> Json:
    """Convert an OTLP ``AnyValue``. OTLP JSON writes 64-bit integers as strings."""
    if not value:
        return None
    ((kind, content),) = value.items()
    if kind == "intValue":
        return int(content)
    if kind == "doubleValue":
        return float(content)
    if kind == "arrayValue":
        return [_value(item) for item in content.get("values", [])]
    if kind == "kvlistValue":
        return {item["key"]: _value(item["value"]) for item in content.get("values", [])}
    if kind in ("stringValue", "boolValue", "bytesValue"):
        return content
    raise ValueError(f"unknown value type {kind!r}")


def _result(result: Json) -> Json:
    """Unwrap ``{"value": ...}`` and ``{"parts": [...]}``.

    ``parts`` are what was sent to the model, so they win if both are present. Conventions before
    the wrapper was introduced recorded the bare result, which is returned unchanged.
    """
    if not isinstance(result, dict) or not result or not result.keys() <= {"value", "parts"}:
        return result
    if isinstance(result.get("parts"), list):
        texts = [part.get("content") for part in result["parts"] if part.get("type") == "text"]
        return "\n".join(text for text in texts if isinstance(text, str))
    return result.get("value")
