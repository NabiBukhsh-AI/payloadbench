from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from payloadbench.config import Config
from payloadbench.errors import NotApplicableError, TraceError
from payloadbench.evaluate import plan
from payloadbench.formats import load_formats
from payloadbench.measure import measure
from payloadbench.models import ToolCall
from payloadbench.projection import project
from payloadbench.recommend import recommend
from payloadbench.sources import load_traces

Write = Callable[..., Path]
Make = Callable[[str, Any], ToolCall]

ROWS = [
    {"id": 1, "body": "long text", "location": {"city": "Oslo", "zip": "1"}},
    {"id": 2, "body": "long text", "location": {"city": "Lima", "zip": "2"}},
]


def test_projection() -> None:
    small = [{"id": 1, "location.city": "Oslo"}, {"id": 2, "location.city": "Lima"}]
    fields = ["id", "location.city"]
    assert project(ROWS, fields) == small
    assert project({"next": "abc", "rows": ROWS}, fields) == {"next": "abc", "rows": small}
    assert project(ROWS[0], fields) == small[0]


def test_projection_edge_cases() -> None:
    assert project([{"id": 1, "a": None}, {"b": 2}], ["a"]) == [{"a": None}, {}]
    assert project({"a.b": 1, "a": {"b": 2}}, ["a.b"]) == {"a.b": 1}
    assert project({"a.b": {"c": 1}}, ["a.b.c"]) == {"a.b.c": 1}
    assert project({"id": 1, "comments": ROWS}, ["id"]) == {"id": 1}
    assert project([], ["id"]) == []
    assert project({"rows": [], "total": 0}, ["id"]) == {"rows": [], "total": 0}
    for payload in (ROWS, {"x": 1}, [1, 2], "text"):
        with pytest.raises(NotApplicableError, match="none of the configured fields"):
            project(payload, ["typo", "id.typo"])


def test_field_variants_are_measured_and_labelled(call: Make, tokenizer: Any) -> None:
    config = Config.model_validate({"tools": {"t": {"fields": ["id", "location.city"]}}})
    formats = load_formats()
    calls = [call("t", ROWS), call("other", ROWS)]
    report = measure(calls, formats=formats, tokenizer=tokenizer, config=config)
    tool = report.tool("t")
    assert tool is not None
    csv = tool.variant("csv+fields")
    assert csv is not None
    assert csv.tokens is not None
    assert csv.tokens.total == len("id,location.city\n1,Oslo\n2,Lima\n")
    assert csv.note == ("loses type information and removes every field except id, location.city")
    assert tool.variant("csv") is not None
    assert tool.variant("csv").tokens is None  # type: ignore[union-attr]
    other = report.tool("other")
    assert other is not None
    assert other.variant("json+fields") is None

    advice = recommend(tool, min_saving=0.05, accuracy_margin=0.05)
    assert advice.variant == "csv+fields"
    assert "removes every field except id, location.city" in advice.reason

    items = plan(
        calls,
        report,
        formats=formats,
        config=config,
        seed=0,
        calls_per_tool=5,
        questions_per_call=50,
    )
    items = [item for item in items if item.tool == "t"]
    asked = [item.question.text for item in items]
    assert asked
    assert not [text for text in asked if "body" in text or "zip" in text]
    assert {"json", "json+fields", "toon+fields", "csv+fields"} <= set(items[0].prompts)


def test_openai_messages(write: Write) -> None:
    conversation = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "search", "arguments": "{}"}},
                {"id": "c2", "type": "custom", "custom": {"name": "shell", "input": "ls"}},
            ],
        },
        {"role": "tool", "tool_call_id": "c2", "content": [{"type": "text", "text": "[1, 2]"}]},
        {"role": "tool", "tool_call_id": "c1", "content": "found"},
    ]
    expected = [("shell", "[1, 2]"), ("search", "found")]

    def load(text: str) -> list[tuple[str, str]]:
        return [(c.tool, c.output) for c in load_traces(write(text))]

    assert load(json.dumps(conversation, indent=2)) == expected
    # The second request repeats the first and adds one result.
    more = [
        *conversation,
        {"role": "assistant", "tool_calls": [{"id": "c3", "function": {"name": "search"}}]},
        {"role": "tool", "tool_call_id": "c3", "content": "found"},
    ]
    log = "\n".join(json.dumps({"model": "m", "messages": m}) for m in (conversation, more))
    assert load(log) == [*expected, ("search", "found")]


@pytest.mark.parametrize(
    ("messages", "message"),
    [
        ([{"role": "tool", "tool_call_id": "x", "content": "a"}], "tool call with ID 'x'"),
        ([{"role": "tool", "content": "a"}], "tool call with ID None"),
        (
            [
                {"role": "assistant", "tool_calls": [{"id": "x", "function": {"name": "t"}}]},
                {"role": "tool", "tool_call_id": "x", "content": None},
            ],
            "no text",
        ),
        ([{"role": "user", "content": "hi"}], "no tool calls found"),
    ],
)
def test_bad_openai_messages(write: Write, messages: Any, message: str) -> None:
    with pytest.raises(TraceError, match=message):
        load_traces(write(json.dumps({"messages": messages})))


def otlp(*results: Any, name: Any = None) -> str:
    spans = [{"name": "chat", "attributes": []}]
    for result in results:
        attributes = [{"key": "gen_ai.tool.name", "value": name or {"stringValue": "t"}}]
        if result is not None:
            attributes.append({"key": "gen_ai.tool.call.result", "value": result})
        spans.append({"name": "execute_tool t", "attributes": attributes})
    return json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]})


def kv(**values: Any) -> Any:
    return {"kvlistValue": {"values": [{"key": k, "value": v} for k, v in values.items()]}}


def test_otlp_spans(write: Write) -> None:
    record = kv(id={"intValue": "7"}, ok={"boolValue": True}, x={"doubleValue": 1.5}, none={})
    part = kv(type={"stringValue": "text"}, content={"stringValue": "seen by the model"})
    text = otlp(
        {"stringValue": '{"id": 1}'},
        kv(value={"arrayValue": {"values": [record]}}),
        kv(value=record, parts={"arrayValue": {"values": [part]}}),
        kv(value={"stringValue": "plain"}),
        record,
        None,
    )
    compact = '{"id":7,"ok":true,"x":1.5,"none":null}'
    assert [c.output for c in load_traces(write(text + "\n" + otlp({"stringValue": "b"})))] == [
        '{"id": 1}',
        f"[{compact}]",
        "seen by the model",
        "plain",
        compact,
        "b",
    ]


def test_bad_otlp(write: Write) -> None:
    with pytest.raises(TraceError, match="opt-in"):
        load_traces(write(otlp(None)))
    with pytest.raises(TraceError, match="unknown value type 'odd'"):
        load_traces(write(otlp({"odd": 1})))
    with pytest.raises(TraceError, match=r"gen_ai\.tool\.name"):
        load_traces(write(otlp({"stringValue": "a"}, name={"intValue": 3})))
    with pytest.raises(TraceError, match="malformed OTLP"):
        load_traces(write('{"resourceSpans": [{"scopeSpans": 3}]}'))


def test_source_can_be_forced(write: Write) -> None:
    with pytest.raises(TraceError, match=r"traces\.jsonl:1: expected an object"):
        load_traces(write(otlp({"stringValue": "a"})), "native")
