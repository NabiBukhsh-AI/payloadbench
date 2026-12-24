"""The JSON data model: strict parsing, comparison and finding records."""

from __future__ import annotations

import json
import math
import re
from typing import Any, TypeAlias

import toon_format

Json: TypeAlias = Any
"""A JSON value: dict, list, str, int, float, bool or None."""

Record: TypeAlias = dict[str, Json]

MAX_DEPTH = 100
"""Deeper payloads are treated as plain text, so recursive code never runs out of stack."""

# A TOON array header: `[3]:`, `[3]{id,name}:`, `[2|]{a|b}:` or the keyed form `[2:]{x,y}:`.
_TOON_HEADER = re.compile(r"\[\d+:?[\t|]?\](?:\{.*\})?:")


def _reject_constant(name: str) -> Json:
    raise ValueError(f"{name} is not valid JSON")


def _finite(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"{text} is out of range")
    return value


def _unique_keys(pairs: list[tuple[str, Json]]) -> Record:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate object key")
    return result


def loads(text: str) -> Json:
    """Parse JSON, refusing anything that could not be written back without losing data."""
    try:
        value = json.loads(
            text,
            parse_constant=_reject_constant,
            parse_float=_finite,
            object_pairs_hook=_unique_keys,
        )
    except RecursionError:
        raise ValueError("nested too deeply") from None
    _check_depth(value)
    return value


def _check_depth(value: Json, left: int = MAX_DEPTH) -> None:
    if is_scalar(value):
        return
    if left == 0:
        raise ValueError(f"nested deeper than {MAX_DEPTH} levels")
    for child in value.values() if isinstance(value, dict) else value:
        _check_depth(child, left - 1)


def dumps(value: Json) -> str:
    """Compact JSON, the baseline."""
    return _dumps(value, separators=(",", ":"))


def dumps_pretty(value: Json) -> str:
    return _dumps(value, indent=2)


def _dumps(value: Json, **options: Any) -> str:
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, **options)
    try:
        text.encode()
    except UnicodeEncodeError:  # an unpaired surrogate only survives as an escape
        text = json.dumps(value, ensure_ascii=True, allow_nan=False, **options)
    return text


def parse_output(text: str) -> tuple[bool, Json]:
    """Return ``(True, payload)`` for structured output and ``(False, None)`` for plain text."""
    try:
        return True, loads(text)
    except ValueError:
        pass
    if _TOON_HEADER.search(text):
        try:
            payload = toon_format.decode(text)
            _check_depth(payload)
            return True, payload
        except (ValueError, RecursionError):
            pass
    return False, None


def same(left: Json, right: Json) -> bool:
    """Equality in the JSON data model: ``1 == 1.0`` but ``1 != true``."""
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(same(v, right[k]) for k, v in left.items())
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(same, left, right))
    return bool(left == right)


def is_scalar(value: Json) -> bool:
    return not isinstance(value, (dict, list))


def _is_records(value: Json) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(v, dict) for v in value)


def find_records(payload: Json) -> tuple[str | None, list[Record]] | None:
    """Locate the records of a payload.

    Returns ``(None, records)`` for a list of objects, and ``(key, records)`` for an object in
    which exactly one value is a list of objects. Returns ``None`` when there are no records.
    """
    if _is_records(payload):
        return None, payload
    if isinstance(payload, dict):
        keys = [key for key, value in payload.items() if _is_records(value)]
        if len(keys) == 1:
            return keys[0], payload[keys[0]]
    return None
