"""Compares a report with a saved baseline. Pure: the CLI decides the exit code."""

from __future__ import annotations

from payloadbench.config import Config
from payloadbench.errors import ReportError
from payloadbench.measure import change
from payloadbench.models import CURRENT, Accuracy, GateResult, Report, ToolGate, ToolReport

_ROUNDING = 1e-9


def compare_with_baseline(before: Report, after: Report, *, config: Config) -> GateResult:
    """Check what each tool really sent: its recorded output, whatever format that was in."""
    if before.tokenizer != after.tokenizer:
        raise ReportError(
            f"the baseline was measured with {before.tokenizer} and this run with "
            f"{after.tokenizer}: pass --tokenizer {before.tokenizer} or renew the baseline"
        )
    notes = []
    compare_accuracy = bool(before.evaluation and after.evaluation)
    if before.evaluation and after.evaluation and before.evaluation.model != after.evaluation.model:
        compare_accuracy = False
        notes.append(
            "Accuracy was not compared, because the baseline used model "
            f"{before.evaluation.model} and this run used {after.evaluation.model}."
        )
    names = sorted({tool.tool for tool in (*before.tools, *after.tools)})
    tools = [
        _check(name, before.tool(name), after.tool(name), config, compare_accuracy)
        for name in names
    ]
    return GateResult(
        passed=not any(tool.failures for tool in tools),
        tokenizer=after.tokenizer,
        approximate=after.approximate,
        synthetic=after.synthetic,
        notes=notes,
        tools=tools,
    )


def _check(
    name: str,
    before: ToolReport | None,
    after: ToolReport | None,
    config: Config,
    compare_accuracy: bool,
) -> ToolGate:
    old = before.recorded.mean if before else None
    if after is None:
        return ToolGate(tool=name, status="missing", before=old, after=None, change=None)
    new = after.recorded.mean
    failures = []
    notes = []
    if old is not None and new > old * (1 + config.max_growth) + _ROUNDING:
        failures.append(f"mean tokens per call grew by more than {config.max_growth:.0%}")
    budget = config.tools[name].max_tokens_per_call if name in config.tools else None
    if budget is not None and new > budget:
        failures.append(f"over the budget of {budget:,g} tokens per call")
    if before and compare_accuracy:
        failure, note = _check_accuracy(before, after, config.accuracy_margin)
        failures += [failure] if failure else []
        notes += [note] if note else []
    return ToolGate(
        tool=name,
        status="fail" if failures else "pass" if before else "new",
        before=old,
        after=new,
        change=change(new, old) if old else None,
        failures=failures,
        notes=notes,
    )


def _check_accuracy(before: ToolReport, after: ToolReport, margin: float) -> tuple[str, str]:
    """Return a failure and a note, either of which may be empty."""
    old, new = _accuracy(before), _accuracy(after)
    if old is None or new is None:
        return "", ""
    summary = (
        f"reading accuracy went from {old.rate:.1%} ({old.correct}/{old.questions}) "
        f"to {new.rate:.1%} ({new.correct}/{new.questions})"
    )
    if not (old.enough_data and new.enough_data):
        return "", f"{summary}, which is not enough data to judge"
    if old.rate - new.rate > margin + _ROUNDING:
        return f"{summary}, beyond the {margin * 100:g}-point margin", ""
    return "", summary


def _accuracy(tool: ToolReport) -> Accuracy | None:
    current = tool.variant(CURRENT)
    return current.accuracy if current else None
