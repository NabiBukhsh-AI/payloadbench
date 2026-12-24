"""Exceptions raised by the library. Only the CLI turns them into messages and exit codes."""

from __future__ import annotations


class PayloadbenchError(Exception):
    """Base class for every error a caller may want to handle."""


class TraceError(PayloadbenchError):
    """A trace file cannot be read."""

    def __init__(self, message: str, line: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.line = line


class ConfigError(PayloadbenchError):
    """The configuration file or an option is invalid."""


class FormatError(PayloadbenchError):
    """A format could not be registered or selected."""


class NotApplicableError(PayloadbenchError):
    """A format cannot represent a payload."""


class TokenizerError(PayloadbenchError):
    """A tokenizer is unknown or cannot be loaded."""


class ProviderError(PayloadbenchError):
    """A model request failed."""


class BudgetError(PayloadbenchError):
    """An evaluation would send more requests than allowed."""


class ReportError(PayloadbenchError):
    """A saved report cannot be read or compared."""


class RecordError(PayloadbenchError):
    """Recording from an MCP server failed."""
