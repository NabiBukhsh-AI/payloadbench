"""Deterministic questions about a payload, with answers computed in code."""

from __future__ import annotations

import random
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator
from decimal import Decimal, InvalidOperation
from itertools import chain, zip_longest
from typing import Literal, NamedTuple, TypeAlias

from payloadbench.payload import Json, Record, dumps, find_records

Answer: TypeAlias = str | int | float | bool
Kind = Literal["lookup", "count", "filtered-count", "extreme", "path"]

MAX_ANSWER_LENGTH = 60

_ID_NAME = re.compile(r"(^|[._-])(id|uuid|key|slug|sku|code)$|(Id|ID|Key)$", re.ASCII)
_FENCE = re.compile(r"\A```[^\n`]*\n(.*?)\n?```\Z", re.DOTALL)
_GROUPED_NUMBER = re.compile(r"-?\d{1,3}(,\d{3})+(\.\d+)?")


class Question(NamedTuple):
    kind: Kind
    text: str
    answer: Answer


def make_questions(payload: Json, *, rng: random.Random, limit: int) -> list[Question]:
    """Up to ``limit`` unambiguous questions, spread over the kinds the payload allows."""
    found = find_records(payload)
    if found is not None:
        key, records = found
        # Name the list only if the object holds other data. Otherwise formats that drop the
        # wrapper, such as CSV, would be asked about a name they do not show.
        where = f" in `{key}`" if key is not None and len(payload) > 1 else ""
        if key is not None and not _nameable(key):
            return []
        groups = _record_questions([_flatten(record) for record in records], where)
    elif isinstance(payload, dict):
        groups = [_path_questions(_flatten(payload))]
    else:
        return []
    for group in groups:
        rng.shuffle(group)
    spread = chain.from_iterable(zip_longest(*groups))
    return [question for question in spread if question is not None][:limit]


def grade(reply: str, expected: Answer) -> bool:
    """Compare a reply with the known answer. Numbers compare by value, text ignores case."""
    text = _clean(reply)
    if isinstance(expected, bool):
        return text.casefold() == str(expected).casefold()
    if isinstance(expected, (int, float)):
        if _GROUPED_NUMBER.fullmatch(text):
            text = text.replace(",", "")
        try:
            return Decimal(text) == Decimal(repr(expected))
        except InvalidOperation:
            return False
    return _normal(text) == _normal(_clean(expected))


def _clean(text: str) -> str:
    text = text.strip()
    if fenced := _FENCE.match(text):
        text = fenced[1].strip()
    while len(text) > 1 and text[0] == text[-1] and text[0] in "\"'`":
        text = text[1:-1].strip()
    return text


def _normal(value: Json) -> str:
    text = value if isinstance(value, str) else dumps(value)
    return unicodedata.normalize("NFC", text).casefold()


def _nameable(name: str) -> bool:
    return bool(name.strip()) and name.isprintable() and "`" not in name


def _answerable(value: Json) -> bool:
    if isinstance(value, str):
        return (
            0 < len(value) <= MAX_ANSWER_LENGTH
            and value.isprintable()
            and value == value.strip()
            and not set(value) & set("\"'`\\")
        )
    return isinstance(value, (bool, int, float))


def _is_number(value: Json) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _flatten(record: Record) -> Record:
    """Scalar values by dotted path. Lists, and paths that could mean two things, are left out."""
    seen: Counter[str] = Counter()
    flat: Record = {}

    def walk(value: Record, prefix: str) -> None:
        for name, child in value.items():
            path = prefix + name
            if isinstance(child, dict):
                walk(child, path + ".")
            elif not isinstance(child, list) and _nameable(path):
                seen[path] += 1
                flat[path] = child

    walk(record, "")
    return {path: value for path, value in flat.items() if seen[path] == 1}


def _path_questions(record: Record) -> list[Question]:
    return [
        Question("path", f"What is the value of `{path}`?", value)
        for path, value in record.items()
        if _answerable(value)
    ]


def _record_questions(records: list[Record], where: str) -> list[list[Question]]:
    paths = list(dict.fromkeys(path for record in records for path in record))
    identifier = _find_identifier(records, paths)
    count_text = f"How many records are{where or ' listed'}?"
    return [
        list(_lookups(records, identifier, where)) if identifier else [],
        [Question("count", count_text, len(records))],
        list(_filtered_counts(records, paths, where)),
        list(_extremes(records, paths, identifier, where)) if identifier else [],
    ]


def _find_identifier(records: list[Record], paths: Iterable[str]) -> str | None:
    """A field whose value singles out every record, preferring names that look like IDs."""

    def unique(path: str) -> bool:
        values = [record.get(path) for record in records]
        return all(
            _answerable(value) and isinstance(value, (str, int)) and not isinstance(value, bool)
            for value in values
        ) and len({_normal(value) for value in values}) == len(values)

    def rank(path: str) -> int:
        return 0 if path.casefold() == "id" else 1 if _ID_NAME.search(path) else 2

    return next((path for path in sorted(paths, key=rank) if unique(path)), None)


def _lookups(records: list[Record], identifier: str, where: str) -> Iterator[Question]:
    for record in records:
        subject = f"the record{where} whose `{identifier}` is `{record[identifier]}`"
        for path, value in record.items():
            if path != identifier and _answerable(value):
                yield Question("lookup", f"What is the value of `{path}` for {subject}?", value)


def _filtered_counts(records: list[Record], paths: Iterable[str], where: str) -> Iterator[Question]:
    for path in paths:
        values = [record[path] for record in records if path in record]
        if not all(_answerable(value) and not isinstance(value, float) for value in values):
            continue
        counts = Counter(_normal(value) for value in values)
        spellings = {_normal(value): _show(value) for value in values}
        if len(counts) == len(values) or len({_show(value) for value in values}) != len(counts):
            continue  # nothing repeats, or two values differ only by case
        for value, count in counts.items():
            if count < len(records):
                text = f"How many records{where} have `{path}` equal to `{spellings[value]}`?"
                yield Question("filtered-count", text, count)


def _extremes(
    records: list[Record], paths: Iterable[str], identifier: str, where: str
) -> Iterator[Question]:
    for path in paths:
        values = [record[path] for record in records if _is_number(record.get(path))]
        if path == identifier or len(values) < 2 or len(values) != len(records):
            continue
        largest = max(values)
        if values.count(largest) == 1:
            text = f"What is the `{identifier}` of the record{where} with the largest `{path}`?"
            yield Question("extreme", text, records[values.index(largest)][identifier])


def _show(value: Json) -> str:
    return value if isinstance(value, str) else dumps(value)
