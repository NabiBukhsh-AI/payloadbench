"""A scripted provider for tests. It never touches the network."""

from __future__ import annotations

from collections.abc import Callable

from payloadbench.models import Reply


class FakeProvider:
    def __init__(self, script: Callable[[str], str | Reply], name: str = "fake") -> None:
        self.identity = {"model": name}
        self.prompts: list[str] = []
        self._script = script

    def complete(self, prompt: str) -> Reply:
        self.prompts.append(prompt)
        reply = self._script(prompt)
        return Reply(text=reply) if isinstance(reply, str) else reply
