"""Markdown report, for pull requests and CI job summaries."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from payloadbench.models import BASELINE, GateResult, Report, ToolReport
from payloadbench.report import text as words

_SPECIAL = re.compile(r"([\\`*_\[\]<>|~#])")


def _escape(text: str) -> str:
    return _SPECIAL.sub(r"\\\1", text)


def _table(columns: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    """The first column and any Note column are text; the rest are numbers."""
    ends = ("Note", "Status")
    rule = ["---" if i == 0 or c in ends else "---:" for i, c in enumerate(columns)]
    body = [[_escape(cell) for cell in row] for row in rows]
    return ["", *("| " + " | ".join(row) + " |" for row in (columns, rule, *body)), ""]


def _tool(tool: ToolReport) -> list[str]:
    lines = [f"### {_escape(tool.tool)}", "", _escape(words.volume(tool))]
    if advice := words.advice(tool):
        status, _, reason = advice.partition(":")
        lines += ["", f"**{_escape(status)}:**{_escape(reason)}"]
    if not tool.variants:
        return [*lines, ""]
    tested = any(variant.accuracy for variant in tool.variants)
    columns = ["Variant", "Total", "Mean", "Median", "p95", "vs json"]
    columns += ["Accuracy", "Points vs json (95% interval)"] if tested else []
    rows = []
    for variant in tool.variants:
        stats = variant.tokens
        row = [variant.name, *["-"] * 5]
        if stats:
            row = [
                variant.name,
                f"{stats.total:,}",
                words.number(stats.mean),
                words.number(stats.median),
                f"{stats.p95:,}",
                words.percent(variant.change or 0.0),
            ]
        if tested:
            row += ["not tested", ""]
            if accuracy := variant.accuracy:
                row[-2] = f"{accuracy.rate:.1%} ({accuracy.correct}/{accuracy.questions})"
                row[-1] = f"{words.points(accuracy.difference)} ({words.interval(accuracy)})"
                if variant.name == BASELINE:
                    row[-1] = "baseline"
        rows.append([*row, words.variant_note(tool, variant)])
    lines += _table([*columns, "Note"], rows)
    speed = [[v.name, *words.speed_cells(v.usage)] for v in tool.variants if v.usage]
    return [*lines, *_table(["Variant", *words.SPEED_COLUMNS], speed)] if speed else lines


def render_markdown(report: Report) -> str:
    overall = report.overall
    lines = ["## payloadbench", "", *(f"- {_escape(line)}" for line in words.header(report)), ""]
    lines += [
        f"**{words.total(report)}**",
        *_table(
            ["Variant", "Total", "vs json", "Note"],
            (
                [v.name, f"{v.tokens:,}", words.percent(v.change), words.overall_note(v)]
                for v in overall.variants
            ),
        ),
    ]
    for tool in report.tools:
        lines += _tool(tool)
    return "\n".join(lines).rstrip() + "\n"


def render_gate_markdown(result: GateResult) -> str:
    rows = (
        [
            tool.tool,
            *words.gate_cells(tool),
            tool.status.upper(),
            "; ".join([*tool.failures, *tool.notes]),
        ]
        for tool in result.tools
    )
    lines = [f"## {words.gate_title(result)}", ""]
    lines += [f"- {_escape(line)}" for line in words.gate_header(result)]
    lines += _table(["Tool", "Before", "After", "Change", "Status", "Note"], rows)
    return "\n".join(lines).rstrip() + "\n"
