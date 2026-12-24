"""Command line interface: parses options, calls the library, prints results."""

from __future__ import annotations

import sys
from enum import StrEnum
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from payloadbench import __version__
from payloadbench.config import Config, load_config
from payloadbench.demo import demo_calls
from payloadbench.errors import PayloadbenchError
from payloadbench.formats import load_formats
from payloadbench.measure import measure as measure_calls
from payloadbench.models import Report, ToolCall
from payloadbench.payload import dumps
from payloadbench.report import RENDERERS
from payloadbench.sources import load_traces
from payloadbench.tokenizers import load_tokenizer

EXIT_USAGE = 2

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    help="Regression testing for the outputs your agent's tools return.",
)


class OutputFormat(StrEnum):
    terminal = "terminal"
    json = "json"


TracesArg = Annotated[Path, typer.Argument(help="Trace file.", show_default=False)]
FormatOpt = Annotated[OutputFormat, typer.Option("--format", help="Report format.")]
OutOpt = Annotated[
    Path | None, typer.Option("--out", help="Write the report to this file.", show_default=False)
]
ConfigOpt = Annotated[
    Path | None, typer.Option("--config", help="Default: ./payloadbench.toml if it exists.")
]
SourceOpt = Annotated[str | None, typer.Option("--source", help="Trace type. Detected by default.")]
TokenizerOpt = Annotated[
    str | None, typer.Option("--tokenizer", help="tiktoken:NAME, hf:REPO_OR_PATH or approx.")
]


def _note(message: str) -> None:
    """Progress goes to stderr so that stdout holds only the report."""
    typer.echo(message, err=True)


def _write(text: str, out: Path | None) -> None:
    if out is None:
        typer.echo(text, nl=False)
        return
    out.write_text(text, encoding="utf-8", newline="\n")
    _note(f"Wrote {out}")


def _write_calls(calls: list[ToolCall], out: Path) -> None:
    lines = (dumps(call.model_dump(exclude_defaults=True)) + "\n" for call in calls)
    out.write_text("".join(lines), encoding="utf-8", newline="\n")


def _settings(config: Path | None, tokenizer: str | None) -> Config:
    settings = load_config(config)
    return settings.model_copy(update={"tokenizer": tokenizer}) if tokenizer else settings


def _measure(calls: list[ToolCall], settings: Config) -> Report:
    return measure_calls(
        calls,
        formats=load_formats(),
        tokenizer=load_tokenizer(settings.tokenizer),
        config=settings,
    )


def _version(value: bool) -> None:
    if value:
        typer.echo(f"payloadbench {__version__}")
        raise typer.Exit


@app.callback()
def _root(
    version: Annotated[
        bool, typer.Option("--version", callback=_version, is_eager=True, help="Show the version.")
    ] = False,
) -> None:
    pass


@app.command()
def demo(
    out: Annotated[Path, typer.Option("--out", help="Trace file to write.")],
    seed: Annotated[int, typer.Option(help="The same seed writes the same file.")] = 0,
) -> None:
    """Write synthetic sample traces."""
    calls = list(demo_calls(seed))
    _write_calls(calls, out)
    _note(f"Wrote {len(calls)} synthetic tool calls to {out}")


@app.command()
def measure(
    traces: TracesArg,
    format: FormatOpt = OutputFormat.terminal,
    out: OutOpt = None,
    config: ConfigOpt = None,
    source: SourceOpt = None,
    tokenizer: TokenizerOpt = None,
) -> None:
    """Count the tokens each tool costs in each format."""
    settings = _settings(config, tokenizer)
    report = _measure(load_traces(traces, source), settings)
    _write(RENDERERS[format.value](report), out)


def main() -> NoReturn:
    """Entry point. Library and file errors become a message and exit code 2."""
    for stream in (sys.stdout, sys.stderr):
        if not stream.isatty() and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")  # Windows pipes default to a legacy code page
    try:
        app()
    except (PayloadbenchError, OSError) as exc:
        _note(f"Error: {exc}")
        sys.exit(EXIT_USAGE)
    sys.exit(0)
