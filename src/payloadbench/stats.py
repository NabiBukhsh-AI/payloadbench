"""Paired accuracy differences with uncertainty."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

from payloadbench.models import Accuracy

MIN_CALLS = 5
MIN_QUESTIONS = 20
RESAMPLES = 2000


def compare(calls: Sequence[Sequence[tuple[bool, bool]]], *, seed: int) -> Accuracy:
    """Compare a variant with the baseline.

    ``calls`` holds, for each tool call, one ``(baseline correct, variant correct)`` pair per
    question. The 95% interval resamples whole calls, because questions about one payload tend to
    be right or wrong together.
    """
    pairs = [pair for call in calls for pair in call]
    questions = len(pairs)
    if not questions:
        raise ValueError("there are no answers to compare")
    totals = [(sum(v - b for b, v in call), len(call)) for call in calls]
    low, high = _bootstrap(totals, random.Random(seed))
    # Rule of three: seeing no loss in n questions still allows a true loss rate of about 3/n.
    # Without this, the interval collapses to a point when every pair agrees.
    unseen = 3 / questions
    losses = sum(b and not v for b, v in pairs)
    if not losses:
        low = max(-1.0, low - unseen)
    if not any(v and not b for b, v in pairs):
        high = min(1.0, high + unseen)
    return Accuracy(
        calls=len(calls),
        questions=questions,
        correct=sum(v for _, v in pairs),
        difference=sum(v - b for b, v in pairs) / questions,
        low=low,
        high=high,
        losses=losses,
        enough_data=len(calls) >= MIN_CALLS and questions >= MIN_QUESTIONS,
        by_call=[(sum(v for _, v in call), len(call)) for call in calls],
    )


def compare_runs(
    before: Sequence[tuple[int, int]], after: Sequence[tuple[int, int]], *, seed: int
) -> tuple[float, float]:
    """The 95% interval of the change in accuracy between two separate runs.

    Each run is one ``(correct, questions)`` pair per call. The runs may have used different
    questions, so they are resampled independently instead of paired.
    """
    rng = random.Random(seed)
    low, high = _middle([_mean(after, rng) - _mean(before, rng) for _ in range(RESAMPLES)])
    # The rule of three again, for each run whose answers were all right or all wrong.
    for run, sign in ((after, 1), (before, -1)):
        correct, questions = (sum(column) for column in zip(*run, strict=True))
        unseen = 3 / questions
        if correct == questions:
            low, high = (low - unseen, high) if sign > 0 else (low, high + unseen)
        elif not correct:
            low, high = (low, high + unseen) if sign > 0 else (low - unseen, high)
    return max(-1.0, low), min(1.0, high)


def _bootstrap(totals: Sequence[tuple[int, int]], rng: random.Random) -> tuple[float, float]:
    return _middle([_mean(totals, rng) for _ in range(RESAMPLES)])


def _mean(totals: Sequence[tuple[int, int]], rng: random.Random) -> float:
    """The mean per question over one resample of whole calls."""
    sample = rng.choices(totals, k=len(totals))
    return sum(value for value, _ in sample) / sum(n for _, n in sample)


def _middle(values: list[float]) -> tuple[float, float]:
    """The bounds of the middle 95%."""
    values.sort()
    return (
        values[math.ceil(0.025 * len(values)) - 1],
        values[math.ceil(0.975 * len(values)) - 1],
    )
