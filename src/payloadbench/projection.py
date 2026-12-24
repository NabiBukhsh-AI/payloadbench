"""Keeps only selected fields of a payload."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

from payloadbench.errors import NotApplicableError
from payloadbench.payload import Json, Record, find_records


def project(payload: Json, fields: Sequence[str]) -> Json:
    """Keep ``fields``, given as names or dotted paths, each flattened to one key.

    They are looked up in the object itself first, then in its records. The other keys of an
    object that holds records, such as ``next_cursor``, are kept.
    """
    if isinstance(payload, dict) and (picked := _pick(payload, fields)):
        return picked
    found = find_records(payload)
    if found is not None:
        key, records = found
        rows = [_pick(record, fields) for record in records]
        if any(rows):
            return rows if key is None else {**payload, key: rows}
    elif payload == [] or (isinstance(payload, dict) and [] in payload.values()):
        return payload  # an empty result has nothing to remove
    raise NotApplicableError("none of the configured fields are present")


def _pick(record: Record, fields: Sequence[str]) -> Record:
    picked = {}
    for field in fields:
        for value in _resolve(record, field):
            picked[field] = value
            break
    return picked


def _resolve(value: Json, path: str) -> Iterator[Json]:
    """Every value ``path`` can mean, the most literal first, since names may contain dots."""
    if not isinstance(value, dict):
        return
    if path in value:
        yield value[path]
    for index in range(len(path) - 1, 0, -1):
        if path[index] == "." and path[:index] in value:
            yield from _resolve(value[path[:index]], path[index + 1 :])
