"""Terminal report."""

from __future__ import annotations

import io

from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

from payloadbench.models import BASELINE, GateResult, Report, ToolReport, VariantReport
from payloadbench.report import text as words


def _table(*columns: str) -> Table:
    table = Table(box=box.SIMPLE_HEAD, pad_edge=False)
    for index, column in enumerate(columns):
        is_text = index == 0 or column == "Note"
        table.add_column(
            column, justify="left" if is_text else "right", overflow="fold", no_wrap=not is_text
        )
    return table


def _tool_table(tool: ToolReport) -> Table:
    table = _table("Variant", "Total", "Mean", "Median", "p95", "vs json", "Note")
    for variant in tool.variants:
        stats = variant.tokens
        cells = (
            [
                f"{stats.total:,}",
                words.number(stats.mean),
                words.number(stats.median),
                f"{stats.p95:,}",
                words.percent(variant.change or 0.0),
            ]
            if stats
            else ["-"] * 5
        )
        table.add_row(Text(variant.name), *cells, Text(words.variant_note(tool, variant)))
    return table


def _accuracy_table(variants: list[VariantReport]) -> Table:
    table = _table("Variant", "Correct", "Accuracy", "Points vs json", "95% interval")
    for variant in variants:
        accuracy = variant.accuracy
        if accuracy is None:
            continue
        is_baseline = variant.name == BASELINE
        table.add_row(
            Text(variant.name),
            f"{accuracy.correct}/{accuracy.questions}",
            f"{accuracy.rate:.1%}",
            "baseline" if is_baseline else words.points(accuracy.difference),
            "" if is_baseline else words.interval(accuracy),
        )
    return table


def _speed_table(variants: list[VariantReport]) -> Table:
    table = _table("Variant", *words.SPEED_COLUMNS)
    for variant in variants:
        if variant.usage:
            table.add_row(Text(variant.name), *words.speed_cells(variant.usage))
    return table


def _console() -> Console:
    """Rendering to a string keeps this module free of side effects."""
    return Console(file=io.StringIO(), width=100, record=True, force_terminal=False)


def _text(console: Console) -> str:
    lines = (line.rstrip() for line in console.export_text().splitlines())
    return "\n".join(lines) + "\n"


def render_gate_terminal(result: GateResult) -> str:
    console = _console()
    console.print(Text(words.gate_title(result)))
    for line in words.gate_header(result):
        console.print(Text(line))
    table = _table("Tool", "Before", "After", "Change", "Status", "Note")
    for tool in result.tools:
        note = "; ".join([*tool.failures, *tool.notes])
        table.add_row(Text(tool.tool), *words.gate_cells(tool), tool.status.upper(), Text(note))
    console.print(table)
    return _text(console)


def render_terminal(report: Report) -> str:
    console = _console()
    for line in words.header(report):
        console.print(Text(line))
    for tool in report.tools:
        console.print()
        console.print(Text(tool.tool, style="bold"))
        console.print(Text(words.volume(tool)))
        if tool.variants:
            console.print(_tool_table(tool))
        tested = [variant for variant in tool.variants if variant.accuracy]
        if tested:
            console.print(_accuracy_table(tested))
        if any(variant.usage for variant in tool.variants):
            console.print(_speed_table(tool.variants))
        if advice := words.advice(tool):
            console.print(Text(advice))
    overall = report.overall
    console.print()
    console.print(Text(words.total(report), "bold"))
    if overall.variants:
        table = _table("Variant", "Total", "vs json", "Note")
        for variant in overall.variants:
            table.add_row(
                Text(variant.name),
                f"{variant.tokens:,}",
                words.percent(variant.change),
                Text(words.overall_note(variant)),
            )
        console.print(table)
    return _text(console)
