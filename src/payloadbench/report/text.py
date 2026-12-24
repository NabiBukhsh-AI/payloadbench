"""Wording shared by the human-readable reports."""

from __future__ import annotations

from payloadbench.models import (
    RECOMMENDED,
    SCOPE,
    Accuracy,
    GateResult,
    OverallVariant,
    Report,
    ToolGate,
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


def provenance(report: Report | GateResult) -> list[str]:
    """Where the numbers come from."""
    approximate = " (approximate: characters / 4, not a real tokenizer)"
    lines = [f"Tokenizer: {report.tokenizer}{approximate if report.approximate else ''}"]
    return [SYNTHETIC, *lines] if report.synthetic else lines


def header(report: Report) -> list[str]:
    """Lines that must accompany every report."""
    lines = provenance(report)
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


def gate_title(result: GateResult) -> str:
    failed = sum(tool.status == "fail" for tool in result.tools)
    if result.passed:
        return "Gate passed"
    return f"Gate failed: {failed} {'tool' if failed == 1 else 'tools'} got worse"


def gate_header(result: GateResult) -> list[str]:
    return [*provenance(result), SCOPE, *(f"Note: {note}" for note in result.notes)]


def gate_cells(tool: ToolGate) -> list[str]:
    before = "-" if tool.before is None else number(round(tool.before, 1))
    after = "-" if tool.after is None else number(round(tool.after, 1))
    return [before, after, "-" if tool.change is None else percent(tool.change)]
