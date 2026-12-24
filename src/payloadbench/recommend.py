"""Decision rules. Pure functions of the measured numbers."""

from __future__ import annotations

import math

from payloadbench.measure import change
from payloadbench.models import (
    BASELINE,
    CURRENT,
    PRETTY,
    RECOMMENDED,
    OverallVariant,
    Recommendation,
    Report,
    ToolReport,
    VariantReport,
)

MIN_BASELINE_ACCURACY = 0.8
"""Below this, a model reads compact JSON too badly for a comparison with it to prove anything."""


def candidates(tool: ToolReport, min_saving: float) -> list[VariantReport]:
    """Variants that fit every call and save enough tokens to matter, cheapest first."""
    eligible = [
        variant
        for variant in tool.variants
        if variant.name.split("+")[0] not in (CURRENT, PRETTY)
        and variant.change is not None
        and variant.change < 0
        and variant.change <= -min_saving
    ]
    return sorted(eligible, key=lambda variant: (variant.change or 0.0, variant.name))


def recommend(tool: ToolReport, *, min_saving: float, accuracy_margin: float) -> Recommendation:
    if not tool.variants:
        return Recommendation(
            status="keep",
            variant=CURRENT,
            reason="Every recorded call returned plain text, so there is no format to compare.",
        )
    cheaper = candidates(tool, min_saving)
    unreadable = _unreadable_baseline(tool)
    unproven: tuple[VariantReport, str] | None = None
    rejected: tuple[VariantReport, str] | None = None
    for variant in cheaper:
        accuracy = variant.accuracy
        good = accuracy and accuracy.enough_data and accuracy.low >= -accuracy_margin
        if good and not unreadable:
            reason = f"{_saving(tool, variant)} and {_accuracy(variant)}{_losses(variant)}."
            return Recommendation(status="switch", variant=variant.name, reason=reason)
        doubt = unreadable if good else _missing_evidence(variant, accuracy_margin)
        if doubt:
            unproven = unproven or (variant, doubt)
        else:
            margin = f"beyond the {accuracy_margin * 100:g}-point margin"
            rejected = rejected or (variant, f"{_accuracy(variant)}, {margin}")
    if unproven:
        variant, doubt = unproven
        reason = f"{_saving(tool, variant)}, but {doubt}{_losses(variant)}{_minify(tool)}."
        return Recommendation(status="unverified", variant=variant.name, reason=reason)
    if rejected:
        variant, problem = rejected
        reason = f"{_saving(tool, variant)}, but {problem}{_minify(tool)}."
    else:
        reason = f"No variant saves at least {min_saving:.1%} against compact JSON{_minify(tool)}."
    return Recommendation(status="keep", variant=BASELINE, reason=reason)


def apply_recommendations(report: Report, *, min_saving: float, accuracy_margin: float) -> Report:
    """Add a recommendation to every tool, and the total they lead to if any says switch."""
    tools = [
        tool.model_copy(
            update={
                "recommendation": recommend(
                    tool, min_saving=min_saving, accuracy_margin=accuracy_margin
                )
            }
        )
        for tool in report.tools
    ]
    chosen = [_chosen(tool) for tool in tools if tool.variants]
    overall = report.overall
    if any(name != BASELINE for name, _, _ in chosen):
        tokens = sum(tokens for _, tokens, _ in chosen)
        total = OverallVariant(
            name=RECOMMENDED,
            tokens=tokens,
            change=change(tokens, sum(baseline for _, _, baseline in chosen)),
            fallback_tools=sum(name == BASELINE for name, _, _ in chosen),
        )
        overall = overall.model_copy(update={"variants": [*overall.variants, total]})
    return report.model_copy(update={"tools": tools, "overall": overall})


def _chosen(tool: ToolReport) -> tuple[str, int, int]:
    advice = tool.recommendation
    name = advice.variant if advice and advice.status == "switch" else BASELINE
    return name, _total(tool, name), _total(tool, BASELINE)


def _total(tool: ToolReport, name: str) -> int:
    variant = tool.variant(name)
    return variant.tokens.total if variant and variant.tokens else 0


def _saving(tool: ToolReport, variant: VariantReport) -> str:
    calls = tool.calls - tool.text_calls
    before = _total(tool, BASELINE) / calls
    after = _total(tool, variant.name) / calls
    return (
        f"{variant.name} uses {-(variant.change or 0.0):.1%} fewer tokens than compact JSON "
        f"({after:,.1f} against {before:,.1f} per call)"
    )


def _accuracy(variant: VariantReport) -> str:
    accuracy = variant.accuracy
    assert accuracy is not None  # callers have checked
    return (
        f"reading accuracy changed by {accuracy.difference * 100:+.1f} points "
        f"(95% interval {accuracy.low * 100:+.1f} to {accuracy.high * 100:+.1f}, "
        f"{accuracy.questions} questions)"
    )


def _missing_evidence(variant: VariantReport, margin: float) -> str | None:
    """Why the accuracy data cannot settle the question, or ``None`` if it can."""
    accuracy = variant.accuracy
    if accuracy is None:
        return "reading accuracy was not tested"
    if not accuracy.enough_data:
        return f"there is not enough data ({accuracy.questions} questions, {accuracy.calls} calls)"
    if not accuracy.losses:
        needed = math.ceil(3 / margin)
        return (
            f"there is not enough data: no losses in {accuracy.questions} questions only rules "
            f"out a drop above {-accuracy.low * 100:.1f} points, and {needed} are needed"
        )
    return None


def _unreadable_baseline(tool: ToolReport) -> str | None:
    """Two formats that are both misread look equally good, so say when that is the case."""
    baseline = tool.variant(BASELINE)
    accuracy = baseline.accuracy if baseline else None
    if accuracy is None or accuracy.rate >= MIN_BASELINE_ACCURACY:
        return None
    return (
        f"the model answered only {accuracy.rate:.1%} of the questions correctly even with compact "
        f"JSON. Below {MIN_BASELINE_ACCURACY:.0%}, similar accuracy proves nothing"
    )


def _losses(variant: VariantReport) -> str:
    return f"; note that {variant.name} {variant.note}" if variant.note else ""


def _minify(tool: ToolReport) -> str:
    """Point out recorded output that is larger than the baseline it is told to keep."""
    current = tool.variant(CURRENT)
    if current is None or current.change is None or current.change < 0.01:
        return ""
    return f"; the recorded output is {current.change:.1%} larger than compact JSON, so minify it"
