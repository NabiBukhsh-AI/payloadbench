from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from payloadbench.config import Config
from payloadbench.errors import ReportError
from payloadbench.formats import load_formats
from payloadbench.gate import compare_with_baseline
from payloadbench.measure import measure
from payloadbench.models import Accuracy, EvaluationInfo, GateResult, Report, ToolCall
from payloadbench.report import RENDERERS, is_report, load_report, render_json
from payloadbench.report.markdown import render_gate_markdown, render_markdown
from payloadbench.report.terminal import render_gate_terminal

SCOPE = "It is not a test of full agent success."


def report(tokenizer: Any, **sizes: int) -> Report:
    """Tools whose recorded output has the given number of characters, one token each."""
    calls = [ToolCall(tool=name, output="x" * size) for name, size in sizes.items()]
    return measure(calls, formats=load_formats(), tokenizer=tokenizer, config=Config())


def gate(before: Report, after: Report, **config: Any) -> GateResult:
    return compare_with_baseline(before, after, config=Config.model_validate(config))


def test_growth(tokenizer: Any) -> None:
    before = report(tokenizer, a=100)
    assert gate(before, report(tokenizer, a=110)).passed
    result = gate(before, report(tokenizer, a=111))
    assert not result.passed
    assert result.tools[0].failures == ["mean tokens per call grew by more than 10%"]
    assert result.tools[0].change == pytest.approx(0.11)
    assert gate(before, report(tokenizer, a=150), max_growth=0.5).passed
    assert gate(before, report(tokenizer, a=1)).passed


def test_growth_from_an_empty_output(tokenizer: Any) -> None:
    result = gate(report(tokenizer, a=0), report(tokenizer, a=5))
    assert (result.passed, result.tools[0].change) == (False, None)


def test_budget_applies_to_known_and_new_tools(tokenizer: Any) -> None:
    budget = {"tools": {"a": {"max_tokens_per_call": 50}, "b": {"max_tokens_per_call": 50}}}
    before = report(tokenizer, a=51)
    result = gate(before, report(tokenizer, a=51, b=51), **budget)
    assert [tool.status for tool in result.tools] == ["fail", "fail"]
    assert result.tools[0].failures == ["over the budget of 50 tokens per call"]
    assert gate(before, report(tokenizer, a=50, b=50), **budget).passed


def test_new_and_missing_tools_are_reported_but_pass(tokenizer: Any) -> None:
    result = gate(report(tokenizer, old=5, same=5), report(tokenizer, new=500, same=5))
    assert result.passed
    assert {tool.tool: tool.status for tool in result.tools} == {
        "new": "new",
        "old": "missing",
        "same": "pass",
    }


def test_reports_from_different_tokenizers_are_refused(tokenizer: Any) -> None:
    before = report(tokenizer, a=5)
    after = before.model_copy(update={"tokenizer": "approx"})
    with pytest.raises(ReportError, match="pass --tokenizer chars or renew"):
        gate(before, after)


def evaluated(
    tokenizer: Any,
    correct: int,
    *,
    questions: int = 60,
    model: str = "m",
    enough: bool = True,
    **extra: Any,
) -> Report:
    calls = [ToolCall(tool="a", output="[1]")]
    base = measure(calls, formats=load_formats(), tokenizer=tokenizer, config=Config())
    accuracy = Accuracy(
        calls=15,
        questions=questions,
        correct=correct,
        difference=0,
        low=-0.05,
        high=0.05,
        losses=0,
        enough_data=enough,
        **extra,
    )
    tool = base.tools[0]
    variants = [
        v.model_copy(update={"accuracy": accuracy if v.name in ("current", "json") else None})
        for v in tool.variants
    ]
    info = EvaluationInfo(model=model, seed=0, calls_per_tool=15, questions_per_call=4)
    return base.model_copy(
        update={"tools": [tool.model_copy(update={"variants": variants})], "evaluation": info}
    )


def test_accuracy_is_gated_when_both_reports_have_it(tokenizer: Any) -> None:
    before = evaluated(tokenizer, 60)
    assert gate(before, evaluated(tokenizer, 57)).passed
    worse = gate(before, evaluated(tokenizer, 56))
    assert not worse.passed
    assert (
        "from 100.0% (60/60) to 93.3% (56/60), beyond the 5-point margin"
        in (worse.tools[0].failures[0])
    )
    assert gate(before, evaluated(tokenizer, 56), accuracy_margin=0.1).passed
    assert gate(before, report(tokenizer, a=3)).passed


def test_accuracy_is_not_judged_without_comparable_data(tokenizer: Any) -> None:
    before = evaluated(tokenizer, 60)
    other = gate(before, evaluated(tokenizer, 1, model="n"))
    assert other.passed
    assert "used model m and this run used n" in other.notes[0]
    scarce = gate(before, evaluated(tokenizer, 1, questions=8, enough=False))
    assert scarce.passed
    assert "not enough data to judge" in scarce.tools[0].notes[0]


def test_the_accuracy_change_has_an_interval(tokenizer: Any) -> None:
    def run(*correct: int) -> Report:
        by_call = [(right, 4) for right in correct]
        return evaluated(tokenizer, sum(correct), questions=4 * len(correct), by_call=by_call)

    perfect = run(*[4] * 15)
    unsure = gate(perfect, run(*[4] * 13, 2, 2)).tools[0]
    assert unsure.accuracy
    assert unsure.accuracy.low
    assert unsure.accuracy.high is not None
    assert unsure.accuracy.low < unsure.accuracy.difference < 0 < unsure.accuracy.high
    assert "a change of -6.7 points (95% interval -" in unsure.failures[0]
    assert unsure.failures[0].endswith("The interval includes no change, so this can be chance")
    clear = gate(perfect, run(*[2] * 15)).tools[0]
    assert "chance" not in clear.failures[0]
    same = gate(perfect, perfect).tools[0]
    assert "a change of +0.0 points (95% interval -5.0 to +5.0)" in same.notes[0]


def test_every_report_states_what_accuracy_means(tokenizer: Any) -> None:
    subject = evaluated(tokenizer, 60)
    result = gate(subject, subject)
    texts = [render(subject) for render in RENDERERS.values()]
    texts += [render_gate_terminal(result), render_gate_markdown(result), render_json(result)]
    for text in texts:
        assert SCOPE in " ".join(text.split())


def test_markdown_escapes_tool_names(call: Callable[..., ToolCall], tokenizer: Any) -> None:
    calls = [call("a|b_<c>", [{"id": 1}]), call("log", "plain")]
    subject = measure(calls, formats=load_formats(), tokenizer=tokenizer, config=Config())
    text = render_markdown(subject)
    assert r"### a\|b\_\<c\>" in text
    assert "excluded from the format comparison: 1 call" in text
    tables = [line for line in text.splitlines() if line.startswith("|")]
    assert {line.replace(r"\|", "").count("|") for line in tables} == {5, 8}
    accuracy = render_markdown(evaluated(tokenizer, 57))
    assert "| current | 3 | 3 | 3 | 3 | +0.0% | 95.0% (57/60) | +0.0 (-5.0 to +5.0) |" in accuracy
    assert "| toon | 6 | 6 | 6 | 6 | +100.0% | not tested |" in accuracy


def test_saved_reports_round_trip(tokenizer: Any, tmp_path: Path) -> None:
    subject = evaluated(tokenizer, 57)
    path = tmp_path / "report.json"
    path.write_text(render_json(subject), encoding="utf-8")
    assert is_report(path)
    assert load_report(path) == subject
    path.write_text(render_json(subject).replace('"schema_version": 1', '"schema_version": 2'))
    with pytest.raises(ReportError, match="schema_version 1"):
        load_report(path)
    with pytest.raises(ReportError, match="No such file"):
        load_report(tmp_path / "missing.json")
    assert not is_report(tmp_path / "missing.json")
