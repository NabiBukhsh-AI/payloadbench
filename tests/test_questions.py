from __future__ import annotations

import random
from typing import Any

import pytest

from payloadbench.questions import Question, grade, make_questions


def ask(payload: Any, seed: int = 0, limit: int = 1000) -> list[Question]:
    return make_questions(payload, rng=random.Random(seed), limit=limit)


def answers(payload: Any) -> dict[str, Any]:
    return {question.text: question.answer for question in ask(payload)}


ISSUES = [
    {"id": 7, "state": "open", "votes": 3, "author": {"name": "Ada"}},
    {"id": 8, "state": "open", "votes": 9, "author": {"name": "Bo"}},
    {"id": 9, "state": "closed", "votes": 1, "author": {"name": "Cy"}},
]


def test_every_question_about_a_list() -> None:
    assert answers(ISSUES) == {
        "What is the value of `state` for the record whose `id` is `7`?": "open",
        "What is the value of `votes` for the record whose `id` is `7`?": 3,
        "What is the value of `author.name` for the record whose `id` is `7`?": "Ada",
        "What is the value of `state` for the record whose `id` is `8`?": "open",
        "What is the value of `votes` for the record whose `id` is `8`?": 9,
        "What is the value of `author.name` for the record whose `id` is `8`?": "Bo",
        "What is the value of `state` for the record whose `id` is `9`?": "closed",
        "What is the value of `votes` for the record whose `id` is `9`?": 1,
        "What is the value of `author.name` for the record whose `id` is `9`?": "Cy",
        "How many records are listed?": 3,
        "How many records have `state` equal to `open`?": 2,
        "How many records have `state` equal to `closed`?": 1,
        "What is the `id` of the record with the largest `votes`?": 8,
    }


def test_a_page_names_its_list_but_a_bare_wrapper_does_not() -> None:
    page = answers({"total": 90, "items": ISSUES})
    assert page["How many records are in `items`?"] == 3
    assert page["How many records in `items` have `state` equal to `open`?"] == 2
    # CSV drops a bare wrapper, so its name must not appear in a question.
    assert answers({"items": ISSUES}) == answers(ISSUES)


def test_single_object() -> None:
    payload = {"id": 1, "location": {"city": "Oslo"}, "tags": ["a"], "none": None, "ok": True}
    assert answers(payload) == {
        "What is the value of `id`?": 1,
        "What is the value of `location.city`?": "Oslo",
        "What is the value of `ok`?": True,
    }


def test_ambiguous_questions_are_skipped() -> None:
    duplicate_ids = [{"id": 1, "n": 1}, {"id": 1, "n": 1}]
    assert answers(duplicate_ids) == {"How many records are listed?": 2}

    tie = [{"id": 1, "n": 5}, {"id": 2, "n": 5}, {"id": 3, "n": 1}]
    assert not [q for q in ask(tie) if q.kind == "extreme"]

    nulls = [{"id": 1, "s": "a"}, {"id": 2, "s": "a"}, {"id": 3, "s": None}]
    assert not [q for q in ask(nulls) if q.kind == "filtered-count"]
    assert not [q for q in ask(nulls) if q.answer is None]

    case = [{"id": 1, "s": "Open"}, {"id": 2, "s": "open"}, {"id": 3, "s": "open"}]
    assert not [q for q in ask(case) if q.kind == "filtered-count"]

    clash = {"a.b": 1, "a": {"b": 2}, "c": 3}
    assert answers(clash) == {"What is the value of `c`?": 3}

    for text in ("x" * 61, "two\nlines", 'say "hi"', " padded", "", "back`tick"):
        assert ask({"text": text}) == []


def test_records_with_different_fields() -> None:
    events = [{"id": 1, "kind": "a"}, {"id": 2, "kind": "a", "n": 4}, {"id": 3, "n": 2}]
    texts = answers(events)
    assert texts["How many records have `kind` equal to `a`?"] == 2
    assert "What is the `id` of the record with the largest `n`?" not in texts


def test_identifier_prefers_id_like_names() -> None:
    rows = [{"price": 5, "userId": "a", "n": 1}, {"price": 6, "userId": "b", "n": 1}]
    assert "What is the value of `price` for the record whose `userId` is `a`?" in answers(rows)


@pytest.mark.parametrize("payload", [[], [1, 2], "text", 5, None, {}, {"items": []}])
def test_payloads_without_questions(payload: Any) -> None:
    assert ask(payload) == []


def test_same_seed_same_questions_spread_over_kinds() -> None:
    first = ask(ISSUES, seed=1, limit=4)
    assert first == ask(ISSUES, seed=1, limit=4)
    assert [q.kind for q in first] == ["lookup", "count", "filtered-count", "extreme"]
    assert any(ask(ISSUES, seed=seed, limit=4) != first for seed in range(2, 6))


@pytest.mark.parametrize(
    ("reply", "expected", "correct"),
    [
        ("open", "open", True),
        (" Open\n", "open", True),
        ('"open"', "open", True),
        ("`open`", "open", True),
        ("```\nopen\n```", "open", True),
        ("```json\n\"open\"\n```", "open", True),
        ("closed", "open", False),
        ("open issues", "open", False),
        ("", "open", False),
        ("42", 42, True),
        ("42.0", 42, True),
        ("1,234", 1234, True),
        ("-1,234.50", -1234.5, True),
        ("12,34", 1234, False),
        ("42 votes", 42, False),
        ("nan", 42, False),
        ("sNaN", 42, False),
        ("0.0000001", 1e-7, True),
        ("9007199254740993", 9007199254740992, False),
        ("True", True, True),
        ("false", True, False),
        ("1", True, False),
        ("007", "007", True),
        ("7", "007", False),
        ("CAFE\u0301", "café", True),
    ],
)  # fmt: skip
def test_grading(reply: str, expected: Any, correct: bool) -> None:
    assert grade(reply, expected) is correct
