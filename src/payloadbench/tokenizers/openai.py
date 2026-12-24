"""OpenAI vocabularies through ``tiktoken``."""

from __future__ import annotations

import tiktoken

from payloadbench.errors import TokenizerError


class TiktokenTokenizer:
    approximate = False

    def __init__(self, encoding: str) -> None:
        if encoding not in tiktoken.list_encoding_names():
            known = ", ".join(tiktoken.list_encoding_names())
            raise TokenizerError(f"unknown tiktoken encoding {encoding!r}: use one of {known}")
        self.name = f"tiktoken:{encoding}"
        self._encoding_name = encoding
        try:
            self._encoding = tiktoken.get_encoding(encoding)
        except (OSError, ValueError) as exc:  # requests' errors are OSErrors
            raise TokenizerError(
                f"cannot load the {encoding} vocabulary, which tiktoken downloads on first use. "
                "Connect once, or set TIKTOKEN_CACHE_DIR to a directory that already holds it, "
                f"or use --tokenizer approx. Cause: {type(exc).__name__}"
            ) from exc

    def count(self, text: str) -> int:
        return len(self._encoding.encode_ordinary(text))

    def belongs_to(self, model: str) -> bool:
        try:
            # Gateways prefix model names with the vendor, as in `openai/gpt-4o`.
            return tiktoken.encoding_name_for_model(model.split("/")[-1]) == self._encoding_name
        except KeyError:
            return False
