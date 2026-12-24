"""A rough estimate that needs no vocabulary."""

from __future__ import annotations


class ApproxTokenizer:
    name = "approx"
    approximate = True

    def __init__(self, _argument: str = "") -> None:
        pass

    def count(self, text: str) -> int:
        return -(-len(text) // 4)

    def belongs_to(self, model: str) -> bool:
        return False
