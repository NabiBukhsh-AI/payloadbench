"""Wording shared by the human-readable reports."""

from __future__ import annotations

from payloadbench.models import (
    RECOMMENDED,
    SCOPE,
    Accuracy,
    OverallVariant,
    Report,
    ToolReport,
    VariantReport,
)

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
    if report.evaluation:
        lines.append(f"Accuracy tested with: {report.evaluation.model}. {SCOPE}")
    else:
        lines.append(f"Reading accuracy was not tested. {SCOPE}")
    return lines + [f"Warning: {warning}" for warning in report.warnings]


def points(value: float) -> str:
    return f"{value * 100:+.1f}"


def interval(accuracy: Accuracy) -> str:
    return f"{points(accuracy.low)} to {points(accuracy.high)}"


def advice(tool: ToolReport) -> str:
    recommendation = tool.recommendation
    if recommendation is None:
        return ""
    status = recommendation.status
    # Only a switch names a target, so that an unverified variant never reads like advice.
    target = f" to {recommendation.variant}" if status == "switch" else ""
    return f"{status.upper()}{target}: {recommendation.reason}"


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
    if variant.name == RECOMMENDED:
        return "json wherever the advice is not to switch"
    tools = "tool" if variant.fallback_tools == 1 else "tools"
    return f"{variant.fallback_tools} {tools} counted as json"
