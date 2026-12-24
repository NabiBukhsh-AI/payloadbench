"""A scripted provider for tests. It never touches the network."""

from __future__ import annotations

from collections.abc import Callable


class FakeProvider:
    def __init__(self, script: Callable[[str], str], name: str = "fake") -> None:
        self.identity = {"model": name}
        self.prompts: list[str] = []
        self._script = script

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self._script(prompt)
