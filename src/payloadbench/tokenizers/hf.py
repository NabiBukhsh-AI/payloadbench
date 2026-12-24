"""Hugging Face tokenizers. Needs the ``hf`` extra."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from payloadbench.errors import TokenizerError


class HuggingFaceTokenizer:
    approximate = False

    def __init__(self, source: str) -> None:
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise TokenizerError(
                "hf: tokenizers need an extra: pip install 'payloadbench[hf]'"
            ) from exc
        self.name = f"hf:{source}"
        self._source = source
        path = Path(source)
        if path.is_dir():
            path /= "tokenizer.json"
        try:
            loaded = (
                Tokenizer.from_file(str(path))
                if path.is_file()
                else Tokenizer.from_pretrained(source)
            )
            self._tokenizer: Any = loaded.compile()
        except Exception as exc:  # the Hub client raises many unrelated types
            raise TokenizerError(f"cannot load Hugging Face tokenizer {source!r}: {exc}") from exc

    def count(self, text: str) -> int:
        encoding = self._tokenizer.encode(
            text,
            add_special_tokens=False,
            encode_special_tokens=True,  # tool output is data, even if it spells a special token
            padding=None,
            truncation=None,  # a tokenizer.json may carry a limit that would cap the count
        )
        return len(encoding.ids)

    def belongs_to(self, model: str) -> bool:
        return model == self._source
