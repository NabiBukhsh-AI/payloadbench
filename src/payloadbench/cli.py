"""Command line interface: parses options, calls the library, prints results."""

from __future__ import annotations

import json
import os
import sys
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, NoReturn

import typer
from rich.console import Console
from rich.progress import Progress

from payloadbench import __version__
from payloadbench.config import Config, load_config
from payloadbench.demo import demo_calls
from payloadbench.errors import ConfigError, PayloadbenchError, ProviderError
from payloadbench.evaluate import (
    ReplyCache,
    add_accuracy,
    ask,
    check_budget,
    plan,
    split_cached,
    unique_prompts,
)
from payloadbench.formats import load_formats
from payloadbench.gate import compare_with_baseline
from payloadbench.measure import measure as measure_calls
from payloadbench.models import EvaluationInfo, Report, ToolCall
from payloadbench.payload import parse_output
from payloadbench.providers import PROVIDERS
from payloadbench.providers.openai import DEFAULT_BASE_URL
from payloadbench.proxy import proxy as run_proxy
from payloadbench.recommend import apply_recommendations
from payloadbench.record import parse_call
from payloadbench.record import record as record_calls
from payloadbench.report import GATE_RENDERERS, RENDERERS, is_report, load_report
from payloadbench.report.text import count
from payloadbench.sources import load_traces
from payloadbench.sources.native import to_line
from payloadbench.tokenizers import load_tokenizer

EXIT_GATE_FAILED = 1
EXIT_USAGE = 2

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    help="Regression testing for the outputs your agent's tools return.",
)


class OutputFormat(StrEnum):
    terminal = "terminal"
    markdown = "markdown"
    json = "json"


TracesArg = Annotated[Path, typer.Argument(help="Trace file.", show_default=False)]
FormatOpt = Annotated[OutputFormat, typer.Option("--format", help="Report format.")]
OutOpt = Annotated[
    Path | None, typer.Option("--out", help="Write the report to this file.", show_default=False)
]
ConfigOpt = Annotated[
    Path | None, typer.Option("--config", help="Default: ./payloadbench.toml if it exists.")
]
SourceOpt = Annotated[
    str | None, typer.Option("--source", help="native, openai or otlp. Default: detect.")
]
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
    out.write_text("".join(map(to_line, calls)), encoding="utf-8", newline="\n")


def _settings(config: Path | None, tokenizer: str | None) -> Config:
    settings = load_config(config)
    return settings.model_copy(update={"tokenizer": tokenizer}) if tokenizer else settings


def _measure(traces: Path, source: str | None, settings: Config) -> Report:
    return measure_calls(
        load_traces(traces, source),
        formats=load_formats(),
        tokenizer=load_tokenizer(settings.tokenizer),
        config=settings,
    )


def _advise(report: Report, settings: Config) -> Report:
    return apply_recommendations(
        report, min_saving=settings.min_saving, accuracy_margin=settings.accuracy_margin
    )


def _parse_params(values: list[str]) -> dict[str, Any]:
    params = {}
    for item in values:
        key, separator, value = item.partition("=")
        if not (key and separator):
            raise ConfigError(f"--param {item!r}: expected key=value")
        try:
            params[key] = json.loads(value)
        except ValueError:
            params[key] = value
    return params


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
    report = _measure(traces, source, settings)
    _write(RENDERERS[format.value](_advise(report, settings)), out)


@app.command()
def evaluate(
    traces: TracesArg,
    model: Annotated[str, typer.Option("--model", help="Model name sent to the provider.")],
    base_url: Annotated[
        str, typer.Option("--base-url", help="Any OpenAI-compatible endpoint.")
    ] = DEFAULT_BASE_URL,
    api_key_env: Annotated[
        str | None,
        typer.Option(
            "--api-key-env",
            help="Environment variable holding the API key. Defaults to OPENAI_API_KEY for the "
            "default base URL, and to sending no key anywhere else.",
        ),
    ] = None,
    param: Annotated[
        list[str] | None, typer.Option("--param", help="Extra request field, key=value.")
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Show the cost and stop before any request.")
    ] = False,
    max_requests: Annotated[
        int, typer.Option(min=0, help="Refuse to send more requests, not counting retries.")
    ] = 500,
    calls_per_tool: Annotated[int, typer.Option(min=1, help="Calls sampled per tool.")] = 15,
    questions_per_call: Annotated[int, typer.Option(min=1, help="Questions per call.")] = 4,
    all_variants: Annotated[
        bool, typer.Option("--all-variants", help="Also test variants that are not cheaper.")
    ] = False,
    concurrency: Annotated[int, typer.Option(min=1, max=64, help="Parallel requests.")] = 4,
    seed: Annotated[int, typer.Option(help="Selects calls and questions.")] = 0,
    cache_dir: Annotated[
        Path, typer.Option(help="Replies are kept here, so an interrupted run resumes for free.")
    ] = Path(".payloadbench/cache"),
    format: FormatOpt = OutputFormat.terminal,
    out: OutOpt = None,
    config: ConfigOpt = None,
    source: SourceOpt = None,
    tokenizer: TokenizerOpt = None,
) -> None:
    """Test whether a model can read each format. Sends trace content to the provider."""
    settings = _settings(config, tokenizer)
    if api_key_env is None and base_url.rstrip("/") == DEFAULT_BASE_URL:
        api_key_env = "OPENAI_API_KEY"
    api_key = os.environ.get(api_key_env) if api_key_env else None
    provider = PROVIDERS["openai"](
        model, base_url=base_url, api_key=api_key, params=_parse_params(param or [])
    )
    calls = load_traces(traces, source)
    formats = load_formats()
    counter = load_tokenizer(settings.tokenizer)
    report = measure_calls(calls, formats=formats, tokenizer=counter, config=settings)
    items = plan(
        calls,
        report,
        formats=formats,
        config=settings,
        seed=seed,
        calls_per_tool=calls_per_tool,
        questions_per_call=questions_per_call,
        all_variants=all_variants,
    )
    prompts = unique_prompts(items)
    cache = ReplyCache(cache_dir)
    _, pending = split_cached(prompts, provider, cache)
    tokens = sum(map(counter.count, pending))
    estimate = f"about {tokens:,} input tokens, counted with {counter.name}"
    _note(f"{len(pending):,} requests to {model} at {base_url} ({estimate})")
    if len(prompts) > len(pending):
        _note(f"{len(prompts) - len(pending):,} replies are already cached")
    if dry_run:
        if len(pending) > max_requests:
            _note(f"A real run would be refused: --max-requests is {max_requests}")
        _note("Dry run: nothing was sent")
        return
    check_budget(len(pending), max_requests)
    if pending and api_key_env and not api_key:
        raise ProviderError(f"set {api_key_env} to your API key")
    with Progress(console=Console(stderr=True), transient=True) as progress:
        task = progress.add_task("Asking", total=len(pending))
        replies = ask(
            prompts,
            provider,
            cache,
            max_requests=max_requests,
            concurrency=concurrency,
            on_reply=lambda: progress.advance(task),
        )
    info = EvaluationInfo(
        model=model,
        seed=seed,
        calls_per_tool=calls_per_tool,
        questions_per_call=questions_per_call,
    )
    report = add_accuracy(report, items, replies, info=info, tokenizer=counter)
    _write(RENDERERS[format.value](_advise(report, settings)), out)


@app.command()
def gate(
    traces: Annotated[
        Path,
        typer.Argument(help="Trace file, or a JSON report from evaluate.", show_default=False),
    ],
    baseline: Annotated[
        Path, typer.Option("--baseline", help="JSON report from measure or evaluate.")
    ],
    format: FormatOpt = OutputFormat.terminal,
    out: OutOpt = None,
    config: ConfigOpt = None,
    source: SourceOpt = None,
    tokenizer: TokenizerOpt = None,
) -> None:
    """Compare with a saved baseline. Exits with 1 if a tool's output got worse."""
    settings = _settings(config, tokenizer)
    before = load_report(baseline)
    after = load_report(traces) if is_report(traces) else _measure(traces, source, settings)
    result = compare_with_baseline(before, after, config=settings)
    _write(GATE_RENDERERS[format.value](result), out)
    if not result.passed:
        raise typer.Exit(EXIT_GATE_FAILED)


@app.command()
def record(
    server: Annotated[
        str, typer.Option("--server", help="Command that starts an MCP server, or its URL.")
    ],
    call: Annotated[
        list[str], typer.Option("--call", help="A call to run: 'TOOL {\"arg\": 1}'. Repeatable.")
    ],
    out: Annotated[Path, typer.Option("--out", help="Trace file to write.")],
    env: Annotated[
        list[str] | None,
        typer.Option("--env", help="Environment variable to pass on to the server. Repeatable."),
    ] = None,
) -> None:
    """Save real tool outputs from an MCP server. Runs only the calls you list."""
    missing = [name for name in env or [] if name not in os.environ]
    if missing:
        raise ConfigError(f"--env: {', '.join(missing)} is not set")
    planned = [parse_call(text) for text in call]
    calls = record_calls(server, planned, env={name: os.environ[name] for name in env or []})
    _write_calls(calls, out)
    _note(f"Wrote {count(len(calls), 'tool call')} to {out}. They may contain private data")
    text = sorted({call.tool for call in calls if not parse_output(call.output)[0]})
    if text:
        _note(f"Not JSON, JSON Lines or TOON, so only their size can be tracked: {', '.join(text)}")


@app.command()
def proxy(
    command: Annotated[
        list[str], typer.Argument(help="Command that starts the MCP server, after --.")
    ],
    out: Annotated[Path, typer.Option("--out", help="Trace file to append to.")],
) -> None:
    """Record live tool outputs. Put this in front of a stdio MCP server in your client's config."""
    code, recorded = run_proxy(
        command, out, client_input=sys.stdin.fileno(), client_output=sys.stdout.buffer
    )
    _note(f"Added {count(recorded, 'tool call')} to {out}. They may contain private data")
    raise typer.Exit(code)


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
