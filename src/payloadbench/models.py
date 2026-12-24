"""Typed domain objects. This module does no I/O and imports nothing from the package."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SCHEMA_VERSION: Literal[1] = 1

CURRENT = "current"
BASELINE = "json"
PRETTY = "json-pretty"
FIELDS_SUFFIX = "+fields"
RECOMMENDED = "recommended"

SCOPE = (
    "Reading accuracy measures whether a model can read values out of a payload. "
    "It is not a test of full agent success."
)

Status = Literal["switch", "keep", "unverified"]
GateStatus = Literal["pass", "fail", "new", "missing"]


class Model(BaseModel):
    model_config = ConfigDict(frozen=True)


class ToolCall(Model):
    """One recorded tool call. ``output`` is the exact text the model saw."""

    tool: str
    output: str
    synthetic: bool = False

    @field_validator("tool")
    @classmethod
    def _printable(cls, value: str) -> str:
        # Tool names reach terminals and Markdown, so control characters are refused here.
        if not value.strip() or not value.isprintable():
            raise ValueError("tool must be a non-empty, printable name")
        return value


class TokenStats(Model):
    total: int
    mean: float
    median: float
    p95: int


class Accuracy(Model):
    """Reading accuracy of one variant, paired with the baseline on identical questions.

    ``difference``, ``low`` and ``high`` are fractions: -0.05 is five points worse than JSON.
    """

    calls: int
    questions: int
    correct: int
    difference: float
    low: float
    high: float
    losses: int
    """Questions the baseline got right and the variant got wrong."""
    enough_data: bool
    by_call: list[tuple[int, int]] = Field(default_factory=list)
    """Correct answers and questions of each call. Empty in reports written before 0.2."""

    @property
    def rate(self) -> float:
        return self.correct / self.questions


class Reply(Model):
    """A model's answer and what the provider said it took. ``None`` means not reported."""

    text: str
    seconds: float | None = None
    """Time of the request that succeeded, without retries or the waits between them."""
    input_tokens: int | None = None
    cached_tokens: int | None = None
    """The part of ``input_tokens`` the provider read from its prompt cache."""
    output_tokens: int | None = None


class Usage(Model):
    """Speed and tokens per request for one variant, as the provider reported them."""

    requests: int
    median_seconds: float
    p95_seconds: float
    input_tokens: float | None
    cached_tokens: float | None
    output_tokens: float | None


class VariantReport(Model):
    name: str
    applicable_calls: int
    tokens: TokenStats | None
    """``None`` unless the variant applies to every structured call."""
    change: float | None
    """Token change against compact JSON: -0.2 is 20% smaller."""
    not_applicable: str | None = None
    note: str = ""
    accuracy: Accuracy | None = None
    usage: Usage | None = None


class Recommendation(Model):
    status: Status
    variant: str
    reason: str


class ToolReport(Model):
    tool: str
    calls: int
    text_calls: int
    recorded: TokenStats
    """Tokens of every recorded call, plain text included."""
    call_share: float
    token_share: float
    variants: list[VariantReport]
    recommendation: Recommendation | None = None

    def variant(self, name: str) -> VariantReport | None:
        return next((v for v in self.variants if v.name == name), None)


class OverallVariant(Model):
    name: str
    tokens: int
    change: float
    fallback_tools: int
    """Tools the variant cannot represent; their compact JSON tokens are used instead."""


class Overall(Model):
    calls: int
    text_calls: int
    tokens: int
    variants: list[OverallVariant]


class AccuracyChange(Model):
    """Accuracy of the recorded output in two separate runs, as fractions."""

    before: float
    after: float
    difference: float
    low: float | None = None
    high: float | None = None
    """The 95% interval, or ``None`` if a report predates it."""


class ToolGate(Model):
    """One tool compared with its saved baseline. Sizes are mean tokens per recorded call."""

    tool: str
    status: GateStatus
    before: float | None
    after: float | None
    change: float | None
    accuracy: AccuracyChange | None = None
    failures: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class GateResult(Model):
    schema_version: Literal[1] = SCHEMA_VERSION
    scope: str = SCOPE
    passed: bool
    tokenizer: str
    approximate: bool
    synthetic: bool
    notes: list[str] = Field(default_factory=list)
    tools: list[ToolGate]


class EvaluationInfo(Model):
    model: str
    seed: int
    calls_per_tool: int
    questions_per_call: int


class Report(Model):
    schema_version: Literal[1] = SCHEMA_VERSION
    scope: str = SCOPE
    tokenizer: str
    approximate: bool
    synthetic: bool
    warnings: list[str] = Field(default_factory=list)
    tools: list[ToolReport]
    overall: Overall
    evaluation: EvaluationInfo | None = None

    def tool(self, name: str) -> ToolReport | None:
        return next((t for t in self.tools if t.tool == name), None)
