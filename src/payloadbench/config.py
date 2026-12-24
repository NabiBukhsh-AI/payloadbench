"""Loads ``payloadbench.toml``."""

from __future__ import annotations

import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from payloadbench.errors import ConfigError

DEFAULT_PATH = Path("payloadbench.toml")


class ToolConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    fields: list[str] = Field(default_factory=list)
    max_tokens_per_call: float | None = Field(default=None, gt=0)

    @field_validator("fields")
    @classmethod
    def _distinct(cls, value: list[str]) -> list[str]:
        if not all(value) or len(set(value)) != len(value):
            raise ValueError("fields must be non-empty and listed once")
        return value


class Config(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tokenizer: str = "tiktoken:o200k_base"
    min_saving: float = Field(default=0.05, ge=0, lt=1)
    accuracy_margin: float = Field(default=0.05, gt=0, lt=1)
    max_growth: float = Field(default=0.10, ge=0)
    tools: dict[str, ToolConfig] = Field(default_factory=dict)

    def fields_for(self, tool: str) -> list[str]:
        return self.tools[tool].fields if tool in self.tools else []


def load_config(path: Path | None = None) -> Config:
    """Load ``path``, or ``payloadbench.toml`` from the working directory if it exists."""
    if path is None:
        if not DEFAULT_PATH.exists():
            return Config()
        path = DEFAULT_PATH
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"{path}: {exc.strerror or exc}") from exc
    except ValueError as exc:
        raise ConfigError(f"{path}: {exc}") from exc
    unknown = data.keys() - {"payloadbench", "tools"}
    if unknown:
        raise ConfigError(f"{path}: unknown section {', '.join(sorted(unknown))}")
    settings = data.get("payloadbench", {})
    if not isinstance(settings, dict) or "tools" in settings:
        raise ConfigError(f"{path}: put tool settings in [tools.NAME] sections")
    try:
        return Config.model_validate({**settings, "tools": data.get("tools", {})})
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(part) for part in first["loc"])
        raise ConfigError(f"{path}: {where}: {first['msg']}") from exc
