"""Renders reports for terminals, Markdown and machines."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from pydantic import ValidationError

from payloadbench.errors import ReportError
from payloadbench.models import SCHEMA_VERSION, GateResult, Report
from payloadbench.report.markdown import render_gate_markdown, render_markdown
from payloadbench.report.terminal import render_gate_terminal, render_terminal


def render_json(report: Report | GateResult) -> str:
    return report.model_dump_json(indent=2) + "\n"


RENDERERS: dict[str, Callable[[Report], str]] = {
    "terminal": render_terminal,
    "markdown": render_markdown,
    "json": render_json,
}
GATE_RENDERERS: dict[str, Callable[[GateResult], str]] = {
    "terminal": render_gate_terminal,
    "markdown": render_gate_markdown,
    "json": render_json,
}


def is_report(path: Path) -> bool:
    """Whether a file is a saved report rather than traces."""
    try:
        data = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and "schema_version" in data


def load_report(path: Path) -> Report:
    try:
        return Report.model_validate_json(path.read_bytes())
    except OSError as exc:
        raise ReportError(f"{path}: {exc.strerror or exc}") from exc
    except ValidationError as exc:
        raise ReportError(
            f"{path}: not a payloadbench report with schema_version {SCHEMA_VERSION}. "
            "Create one with: payloadbench measure TRACES --format json --out FILE"
        ) from exc
