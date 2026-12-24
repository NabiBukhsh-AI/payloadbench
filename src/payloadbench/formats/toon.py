"""TOON, through the official ``toon-format`` library."""

from __future__ import annotations

import toon_format

from payloadbench.errors import NotApplicableError
from payloadbench.payload import Json, same


class ToonFormat:
    name = "toon"
    note = ""

    def encode(self, payload: Json) -> str:
        try:
            return toon_format.encode(payload)
        except ValueError as exc:
            raise NotApplicableError(str(exc)) from exc

    def verify(self, payload: Json, text: str) -> bool:
        return same(toon_format.decode(text), payload)
