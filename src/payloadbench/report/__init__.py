"""Renders reports for terminals, Markdown and machines."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from pydantic import ValidationError

from payloadbench.errors import ReportError
from payloadbench.models import SCHEMA_VERSION, Report
from payloadbench.report.terminal import render_terminal


def render_json(report: Report) -> str:
    return report.model_dump_json(indent=2) + "\n"


RENDERERS: dict[str, Callable[[Report], str]] = {
    "terminal": render_terminal,
    "json": render_json,
}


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
