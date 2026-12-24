"""Tokenizers, selected with ``tiktoken:NAME``, ``hf:REPO_OR_PATH`` or ``approx``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from payloadbench.errors import TokenizerError
from payloadbench.tokenizers.approx import ApproxTokenizer
from payloadbench.tokenizers.hf import HuggingFaceTokenizer
from payloadbench.tokenizers.openai import TiktokenTokenizer


class Tokenizer(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def approximate(self) -> bool: ...

    def count(self, text: str) -> int: ...

    def belongs_to(self, model: str) -> bool:
        """Whether this is known to be the tokenizer ``model`` uses."""


TOKENIZERS: dict[str, Callable[[str], Tokenizer]] = {
    "tiktoken": TiktokenTokenizer,
    "hf": HuggingFaceTokenizer,
    "approx": ApproxTokenizer,
}


def load_tokenizer(spec: str) -> Tokenizer:
    kind, _, argument = spec.partition(":")
    if kind not in TOKENIZERS or bool(argument) == (kind == "approx"):
        raise TokenizerError(
            f"unknown tokenizer {spec!r}: use tiktoken:NAME, hf:REPO_OR_PATH or approx"
        )
    return TOKENIZERS[kind](argument)
