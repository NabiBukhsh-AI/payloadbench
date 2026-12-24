"""Compact and pretty-printed JSON."""

from __future__ import annotations

from payloadbench.models import BASELINE, PRETTY
from payloadbench.payload import Json, dumps, dumps_pretty, loads, same


class JsonFormat:
    name = BASELINE
    note = ""

    def encode(self, payload: Json) -> str:
        return dumps(payload)

    def verify(self, payload: Json, text: str) -> bool:
        return same(loads(text), payload)


class PrettyJsonFormat(JsonFormat):
    name = PRETTY
    note = "for reference, never recommended"

    def encode(self, payload: Json) -> str:
        return dumps_pretty(payload)
