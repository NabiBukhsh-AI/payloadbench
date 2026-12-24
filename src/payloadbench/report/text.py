"""Wording shared by the human-readable reports."""

from __future__ import annotations

from payloadbench.models import OverallVariant, Report, ToolReport, VariantReport

SYNTHETIC = "Synthetic demo data. These numbers say nothing about real tools."


def percent(value: float) -> str:
    return f"{value:+.1%}"


def share(value: float) -> str:
    return f"{value:.1%}"


def number(value: float) -> str:
    return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.1f}"


def header(report: Report) -> list[str]:
    """Lines that must accompany every report."""
    approximate = " (approximate: characters / 4, not a real tokenizer)"
    lines = [f"Tokenizer: {report.tokenizer}{approximate if report.approximate else ''}"]
    if report.synthetic:
        lines.insert(0, SYNTHETIC)
    return lines + [f"Warning: {warning}" for warning in report.warnings]


def volume(tool: ToolReport) -> str:
    line = (
        f"{tool.calls:,} calls ({share(tool.call_share)} of calls), "
        f"{tool.recorded.total:,} tokens ({share(tool.token_share)} of tokens)"
    )
    if tool.text_calls:
        line += (
            f". {tool.text_calls:,} plain-text calls are counted here "
            "but excluded from the format comparison"
        )
    return line


def variant_note(tool: ToolReport, variant: VariantReport) -> str:
    if variant.not_applicable:
        structured = tool.calls - tool.text_calls
        covered = f"{variant.applicable_calls}/{structured} calls"
        return f"not applicable ({covered}): {variant.not_applicable}"
    return variant.note


def overall_note(variant: OverallVariant) -> str:
    if not variant.fallback_tools:
        return ""
    tools = "tool" if variant.fallback_tools == 1 else "tools"
    return f"{variant.fallback_tools} {tools} counted as json"
