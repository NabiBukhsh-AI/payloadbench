from __future__ import annotations

from typing import Any

import pytest

from payloadbench.models import (
    Accuracy,
    Overall,
    Report,
    TokenStats,
    ToolReport,
    VariantReport,
)
from payloadbench.recommend import apply_recommendations, recommend
from payloadbench.stats import compare

BOTH, LOSS, WIN, NEITHER = (True, True), (True, False), (False, True), (False, False)


def test_full_agreement_uses_the_rule_of_three() -> None:
    result = compare([[BOTH, BOTH, NEITHER, BOTH]] * 15, seed=0)
    assert (result.calls, result.questions, result.correct) == (15, 60, 45)
    assert (result.difference, result.losses, result.enough_data) == (0, 0, True)
    assert (result.low, result.high) == (-0.05, 0.05)


def test_a_lucky_win_does_not_prove_more_than_full_agreement() -> None:
    result = compare([[BOTH] * 4] * 4 + [[BOTH, BOTH, BOTH, WIN]], seed=0)
    assert result.difference == 0.05
    assert result.low == pytest.approx(-0.15)


def test_clearly_worse() -> None:
    result = compare([[LOSS, LOSS, BOTH, BOTH], [LOSS, BOTH, BOTH, BOTH]] * 10, seed=0)
    assert result.difference == -0.375
    assert -0.5 <= result.low < -0.375 < result.high < 0
    assert result == compare([[LOSS, LOSS, BOTH, BOTH], [LOSS, BOTH, BOTH, BOTH]] * 10, seed=0)


def test_clearly_better() -> None:
    result = compare([[WIN, WIN, BOTH, BOTH], [WIN, BOTH, BOTH, BOTH]] * 10, seed=0)
    assert 0 < result.low < 0.375 < result.high


def test_interval_resamples_whole_calls() -> None:
    """The same answers are less certain when they fail together."""
    together = compare([[LOSS] * 4] * 5 + [[BOTH] * 4] * 15, seed=0)
    apart = compare([[LOSS, BOTH, BOTH, BOTH]] * 20, seed=0)
    assert together.difference == apart.difference == -0.25
    assert together.high - together.low > apart.high - apart.low


def test_too_little_data() -> None:
    assert not compare([[BOTH] * 10] * 4, seed=0).enough_data
    assert not compare([[BOTH] * 3] * 6, seed=0).enough_data
    assert compare([[BOTH] * 4] * 5, seed=0).enough_data
    with pytest.raises(ValueError, match="no answers"):
        compare([], seed=0)


def accuracy(low: float, *, questions: int = 60, losses: int = 1, enough: bool = True) -> Accuracy:
    return Accuracy(
        calls=15,
        questions=questions,
        correct=questions - losses,
        difference=low / 2,
        low=low,
        high=0.02,
        losses=losses,
        enough_data=enough,
    )


def variant(name: str, total: int, acc: Accuracy | None = None, note: str = "") -> VariantReport:
    stats = TokenStats(total=total, mean=total / 10, median=total / 10, p95=total)
    return VariantReport(
        name=name,
        applicable_calls=10,
        tokens=stats,
        change=total / 1000 - 1,
        accuracy=acc,
        note=note,
    )


def tool(*variants: VariantReport, current: int = 1000, name: str = "t") -> ToolReport:
    every = [variant("current", current), variant("json", 1000), *variants]
    stats = every[0].tokens
    assert stats is not None
    return ToolReport(
        tool=name,
        calls=10,
        text_calls=0,
        recorded=stats,
        call_share=1,
        token_share=1,
        variants=every if variants or current != 1000 else [],
    )


def decide(subject: ToolReport, **options: Any) -> tuple[str, str, str]:
    result = recommend(subject, **{"min_saving": 0.05, "accuracy_margin": 0.05, **options})
    return result.status, result.variant, result.reason


def test_switch_to_the_cheapest_variant_that_reads_well() -> None:
    status, name, reason = decide(
        tool(
            variant("csv", 500, accuracy(-0.20), "loses type information"),
            variant("toon", 600, accuracy(-0.04)),
            variant("other", 700, accuracy(-0.01)),
        )
    )
    assert (status, name) == ("switch", "toon")
    assert "40.0% fewer tokens" in reason
    assert "60.0 against 100.0 per call" in reason
    assert "95% interval -4.0 to +2.0, 60 questions" in reason


def test_keep_when_the_cheaper_format_reads_badly() -> None:
    status, name, reason = decide(tool(variant("toon", 600, accuracy(-0.20))))
    assert (status, name) == ("keep", "json")
    assert "beyond the 5-point margin" in reason
    assert decide(tool(variant("toon", 600, accuracy(-0.20))), accuracy_margin=0.3)[0] == "switch"


def test_no_switch_when_the_model_misreads_json_too() -> None:
    def with_baseline(correct: int, low: float, losses: int = 0) -> ToolReport:
        subject = tool(variant("toon", 600, accuracy(low, losses=losses)))
        base = accuracy(-0.05).model_copy(update={"correct": correct})
        variants = [
            v.model_copy(update={"accuracy": base}) if v.name == "json" else v
            for v in subject.variants
        ]
        return subject.model_copy(update={"variants": variants})

    assert decide(with_baseline(48, -0.05))[0] == "switch"
    status, name, reason = decide(with_baseline(47, -0.05))
    assert (status, name) == ("unverified", "toon")
    assert "the model answered only 78.3% of the questions correctly even with compact" in reason
    assert decide(with_baseline(47, -0.30, losses=9))[0] == "keep"  # worse is still worse


def test_keep_when_nothing_is_cheaper() -> None:
    small = variant("toon", 960, accuracy(0.0))
    assert decide(tool(small))[:2] == ("keep", "json")
    assert decide(tool(small), min_saving=0.04)[0] == "switch"
    assert decide(tool(variant("toon", 1200)))[:2] == ("keep", "json")


def test_keep_mentions_output_that_should_be_minified() -> None:
    reason = decide(tool(variant("json-pretty", 500), current=1500))[2]
    assert "recorded output is 50.0% larger than compact JSON, so minify it" in reason


def test_keep_for_plain_text_tools() -> None:
    assert decide(tool())[:2] == ("keep", "current")


def test_unverified() -> None:
    untested = decide(tool(variant("toon", 600)))
    assert untested[:2] == ("unverified", "toon")
    assert "not tested" in untested[2]
    scarce = decide(tool(variant("toon", 600, accuracy(0.0, questions=8, enough=False))))
    assert scarce[0] == "unverified"
    assert "8 questions, 15 calls" in scarce[2]


def test_agreement_on_too_few_questions_is_unverified_not_a_failure() -> None:
    result = decide(tool(variant("toon", 600, accuracy(-0.15, questions=20, losses=0))))
    assert result[0] == "unverified"
    assert "rules out a drop above 15.0 points, and 60 are needed" in result[2]


def test_overall_total_follows_the_advice() -> None:
    switching = tool(variant("toon", 600, accuracy(0.0)), name="a")
    keeping = tool(variant("toon", 1300), name="b")
    report = Report(
        tokenizer="x",
        approximate=False,
        synthetic=False,
        tools=[switching, keeping],
        overall=Overall(calls=20, text_calls=0, tokens=2000, variants=[]),
    )
    advised = apply_recommendations(report, min_saving=0.05, accuracy_margin=0.05)
    (total,) = advised.overall.variants
    assert (total.name, total.tokens, total.change) == ("recommended", 1600, pytest.approx(-0.2))
