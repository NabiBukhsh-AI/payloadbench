"""Model providers used to test whether a payload can be read."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Protocol

from payloadbench.providers.openai import OpenAICompatibleProvider


class Provider(Protocol):
    @property
    def identity(self) -> Mapping[str, Any]:
        """Everything besides the prompt that affects the answer. Never contains a secret."""

    def complete(self, prompt: str) -> str:
        """Return the model's reply, or raise ``ProviderError``. Called from several threads."""


PROVIDERS: dict[str, Callable[..., Provider]] = {"openai": OpenAICompatibleProvider}
