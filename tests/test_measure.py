from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import toon_format

from payloadbench.config import Config
from payloadbench.demo import demo_calls
from payloadbench.formats import load_formats
from payloadbench.measure import measure, token_stats
from payloadbench.models import Report, ToolCall
from payloadbench.payload import dumps
from payloadbench.tokenizers.approx import ApproxTokenizer

Make = Callable[[str, Any], ToolCall]


def run(calls: list[ToolCall], tokenizer: Any, **config: Any) -> Report:
    return measure(
        calls, formats=load_formats(), tokenizer=tokenizer, config=Config.model_validate(config)
    )


def test_token_stats() -> None:
    stats = token_stats([10, 1, 2, 3])
    assert (stats.total, stats.mean, stats.median, stats.p95) == (16, 4.0, 2.5, 10)
    assert token_stats(list(range(1, 101))).p95 == 95


def test_overall_saving_is_weighted_by_volume(call: Make, tokenizer: Any) -> None:
    """A rare tool with a large saving must not hide a common tool that gets bigger."""
    flat = [{"identifier": n, "description": "x"} for n in range(20)]
    irregular = [{"a": 1}, {"b": [{"c": 1}, {"d": {"e": 2}}]}]
    calls = [call("rare", flat)] + [call("common", irregular)] * 400
    report = run(calls, tokenizer)

    toon = {t.tool: t.variant("toon").change for t in report.tools}  # type: ignore[union-attr]
    assert toon["rare"] < -0.5
    assert toon["common"] > 0
    assert sum(toon.values()) / 2 < 0  # averaging percentages claims a saving

    toon_total = len(toon_format.encode(flat)) + 400 * len(toon_format.encode(irregular))
    json_total = len(dumps(flat)) + 400 * len(dumps(irregular))
    expected = toon_total / json_total - 1
    overall = next(v for v in report.overall.variants if v.name == "toon")
    assert overall.change == pytest.approx(expected)
    assert overall.change > 0  # the real bill goes up


def test_shares_and_order(call: Make, tokenizer: Any) -> None:
    report = run([call("small", [1])] * 3 + [call("big", ["x" * 95])], tokenizer)
    assert [t.tool for t in report.tools] == ["big", "small"]
    big = report.tools[0]
    assert big.call_share == 0.25
    assert big.token_share == pytest.approx(99 / 108)


def test_plain_text_is_counted_but_not_compared(call: Make, tokenizer: Any) -> None:
    report = run([call("t", [1, 2]), call("t", "Not found."), call("log", "all text")], tokenizer)
    tool = report.tool("t")
    assert tool is not None
    assert (tool.calls, tool.text_calls, tool.recorded.total) == (2, 1, 15)
    current = tool.variant("current")
    assert current is not None
    assert current.tokens is not None
    assert current.tokens.total == 5
    log = report.tool("log")
    assert log is not None
    assert (log.text_calls, log.variants) == (1, [])
    assert (report.overall.text_calls, report.overall.tokens) == (2, 23)


def test_a_variant_must_fit_every_call(call: Make, tokenizer: Any) -> None:
    report = run([call("t", [{"a": 1}]), call("t", [{"a": [1]}])], tokenizer)
    csv = report.tools[0].variant("csv")
    assert csv is not None
    assert (csv.applicable_calls, csv.tokens, csv.change) == (1, None, None)
    assert csv.not_applicable == "records contain nested values"
    overall = {v.name: v for v in report.overall.variants}
    assert overall["csv"].tokens == overall["json"].tokens
    assert overall["csv"].fallback_tools == 1


def test_current_is_kept_byte_for_byte(call: Make, tokenizer: Any) -> None:
    pretty = '{\n    "a" : 1\n}\n'
    report = run([call("t", pretty)], tokenizer)
    sizes = {v.name: v.tokens.total for v in report.tools[0].variants if v.tokens}
    assert sizes == {"current": len(pretty), "json": 7, "json-pretty": 12, "toon": 4}


def test_unused_tool_config_is_reported(call: Make, tokenizer: Any) -> None:
    report = run([call("t", [1])], tokenizer, tools={"typo": {}})
    assert report.warnings == ["The config names tool 'typo', which has no recorded calls."]


def test_demo_data_is_seeded_labelled_and_does_not_flatter_toon() -> None:
    calls = list(demo_calls(0))
    assert calls == list(demo_calls(0))
    assert calls != list(demo_calls(1))
    report = run(calls, ApproxTokenizer())
    assert report.synthetic
    assert report.approximate
    changes = {t.tool: t.variant("toon").change for t in report.tools}  # type: ignore[union-attr]
    assert changes["search_products"] < 0
    assert max(changes.values()) > 0
