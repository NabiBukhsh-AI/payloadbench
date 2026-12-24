"""Token cost per tool and variant. Pure: no network, printing or clock."""

from __future__ import annotations

import functools
import math
import statistics
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import NamedTuple

from payloadbench.config import Config
from payloadbench.errors import NotApplicableError
from payloadbench.formats import Format, encode_checked
from payloadbench.models import (
    BASELINE,
    CURRENT,
    FIELDS_SUFFIX,
    Overall,
    OverallVariant,
    Report,
    TokenStats,
    ToolCall,
    ToolReport,
    VariantReport,
)
from payloadbench.payload import Json, parse_output
from payloadbench.projection import project
from payloadbench.tokenizers import Tokenizer


class Rendered(NamedTuple):
    """A payload in one variant: either its text or why there is none."""

    text: str | None
    problem: str = ""


def render_variants(
    call: ToolCall, payload: Json, formats: Mapping[str, Format], fields: Sequence[str] = ()
) -> dict[str, Rendered]:
    """The text of every variant of one structured call."""
    rendered = {CURRENT: Rendered(call.output)}
    rendered |= {name: _render(fmt, payload) for name, fmt in formats.items()}
    if fields:
        rendered |= {
            name + FIELDS_SUFFIX: _render(fmt, payload, fields) for name, fmt in formats.items()
        }
    return rendered


def _render(fmt: Format, payload: Json, fields: Sequence[str] = ()) -> Rendered:
    try:
        return Rendered(encode_checked(fmt, project(payload, fields) if fields else payload))
    except NotApplicableError as exc:
        return Rendered(None, str(exc))


def token_stats(counts: Sequence[int]) -> TokenStats:
    ordered = sorted(counts)
    return TokenStats(
        total=sum(ordered),
        mean=statistics.fmean(ordered),
        median=statistics.median(ordered),
        p95=ordered[nearest_rank(0.95, len(ordered))],
    )


def nearest_rank(quantile: float, count: int) -> int:
    """The index of a quantile in ``count`` sorted values."""
    return math.ceil(quantile * count) - 1


def change(tokens: float, baseline: float) -> float:
    return tokens / baseline - 1 if baseline else 0.0


def measure(
    calls: Iterable[ToolCall],
    *,
    formats: Mapping[str, Format],
    tokenizer: Tokenizer,
    config: Config,
) -> Report:
    calls = list(calls)
    count = functools.cache(tokenizer.count)
    by_tool: dict[str, list[ToolCall]] = {}
    for call in calls:
        by_tool.setdefault(call.tool, []).append(call)
    all_tokens = sum(count(call.output) for call in calls)

    tools = []
    for tool, tool_calls in by_tool.items():
        recorded = token_stats([count(call.output) for call in tool_calls])
        structured = [(call, *parse_output(call.output)) for call in tool_calls]
        fields = config.fields_for(tool)
        rows = [
            render_variants(call, payload, formats, fields)
            for call, ok, payload in structured
            if ok
        ]
        tools.append(
            ToolReport(
                tool=tool,
                calls=len(tool_calls),
                text_calls=len(tool_calls) - len(rows),
                recorded=recorded,
                call_share=len(tool_calls) / len(calls),
                token_share=recorded.total / all_tokens if all_tokens else 0.0,
                variants=_variant_reports(rows, formats, fields, count) if rows else [],
            )
        )
    tools.sort(key=lambda t: (-t.recorded.total, t.tool))

    unused = sorted(config.tools.keys() - by_tool.keys())
    return Report(
        tokenizer=tokenizer.name,
        approximate=tokenizer.approximate,
        synthetic=any(call.synthetic for call in calls),
        warnings=[
            f"The config names tool {name!r}, which has no recorded calls." for name in unused
        ],
        tools=tools,
        overall=overall(tools),
    )


def _variant_reports(
    rows: Sequence[Mapping[str, Rendered]],
    formats: Mapping[str, Format],
    fields: Sequence[str],
    count: Callable[[str], int],
) -> list[VariantReport]:
    baseline = sum(count(row[BASELINE].text or "") for row in rows)
    reports = []
    for name in rows[0]:
        texts = [row[name].text for row in rows]
        present = [text for text in texts if text is not None]
        problems = Counter(row[name].problem for row in rows if row[name].text is None)
        stats = None if problems else token_stats([count(text) for text in present])
        reports.append(
            VariantReport(
                name=name,
                applicable_calls=len(present),
                tokens=stats,
                change=change(stats.total, baseline) if stats else None,
                not_applicable=problems.most_common(1)[0][0] if problems else None,
                note=_note(name, formats, fields),
            )
        )
    return reports


def _note(name: str, formats: Mapping[str, Format], fields: Sequence[str]) -> str:
    base = name.removesuffix(FIELDS_SUFFIX)
    notes = [formats[base].note] if base in formats and formats[base].note else []
    if base != name:
        notes.append(f"removes every field except {', '.join(fields)}")
    return " and ".join(notes)


def overall(tools: Sequence[ToolReport]) -> Overall:
    """Totals over every structured call, so each tool counts by its real volume."""
    names = dict.fromkeys(variant.name for tool in tools for variant in tool.variants)
    baseline = sum(_tokens(tool, BASELINE) or 0 for tool in tools)
    variants = []
    for name in names:
        fallback = 0
        total = 0
        for tool in tools:
            if not tool.variants:
                continue
            tokens = _tokens(tool, name)
            if tokens is None:
                fallback += 1
                tokens = _tokens(tool, BASELINE) or 0
            total += tokens
        variants.append(
            OverallVariant(
                name=name, tokens=total, change=change(total, baseline), fallback_tools=fallback
            )
        )
    return Overall(
        calls=sum(tool.calls for tool in tools),
        text_calls=sum(tool.text_calls for tool in tools),
        tokens=sum(tool.recorded.total for tool in tools),
        variants=variants,
    )


def _tokens(tool: ToolReport, name: str) -> int | None:
    variant = tool.variant(name)
    return variant.tokens.total if variant and variant.tokens else None
