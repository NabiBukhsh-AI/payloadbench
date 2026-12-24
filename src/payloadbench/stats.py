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
    )


def _bootstrap(totals: Sequence[tuple[int, int]], rng: random.Random) -> tuple[float, float]:
    means = []
    for _ in range(RESAMPLES):
        sample = rng.choices(totals, k=len(totals))
        means.append(sum(d for d, _ in sample) / sum(n for _, n in sample))
    means.sort()
    return means[math.ceil(0.025 * RESAMPLES) - 1], means[math.ceil(0.975 * RESAMPLES) - 1]
