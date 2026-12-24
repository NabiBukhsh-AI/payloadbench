from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from payloadbench.models import ToolCall


class CharTokenizer:
    """One token per character, so expected counts can be worked out by hand."""

    name = "chars"
    approximate = False

    def count(self, text: str) -> int:
        return len(text)

    def belongs_to(self, model: str) -> bool:
        return model == "chars-model"


@pytest.fixture
def tokenizer() -> CharTokenizer:
    return CharTokenizer()


@pytest.fixture
def call() -> Callable[[str, Any], ToolCall]:
    def make(tool: str, payload: Any) -> ToolCall:
        text = payload if isinstance(payload, str) else json.dumps(payload, separators=(",", ":"))
        return ToolCall(tool=tool, output=text)

    return make


@pytest.fixture
def write(tmp_path: Path) -> Callable[..., Path]:
    def make(text: str, name: str = "traces.jsonl") -> Path:
        path = tmp_path / name
        path.write_text(text, encoding="utf-8", newline="")
        return path

    return make


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Run in an empty directory, so no real config, cache or key is ever picked up."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
