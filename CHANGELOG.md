# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `proxy`: records live tool outputs between an MCP client and a stdio server.
- `evaluate`: response times and input, cached and output tokens per request for each variant.
- `gate`: a 95% interval for the change in reading accuracy.
- `payloadbench.aio`: `evaluate` and `record` for programs that run an event loop.
- Each retry of a model request is shown with its reason.

### Changed

- JSON Lines output, which MCP tools send for a returned list, counts as a list of records instead of
  plain text. The figures of such tools change, so renew their baselines.
- `Provider.complete` returns a `Reply` instead of a string.

### Fixed

- After a failed request, no further paid requests are started.
- `evaluate` no longer advises a switch when the model answers less than 80% of the questions
  correctly with compact JSON.

## [0.1.0] - 2026-12-24

### Added

- `measure`: token cost per tool for the recorded text, compact JSON, pretty JSON, TOON and CSV,
  weighted by call volume.
- `evaluate`: reading accuracy on generated questions, with paired differences, 95% intervals, a
  reply cache, `--dry-run` and `--max-requests`.
- `gate`: comparison with a saved baseline, token budgets, and exit code 1 on failure.
- `record`: tool outputs from an MCP server, running only the calls listed.
- `demo`: synthetic, seeded sample traces.
- Trace sources: native JSON Lines, OpenAI messages and OTLP JSON.
- Field projection with `+fields` variants.
- Terminal, Markdown and JSON reports.
- Third-party formats through the `payloadbench.formats` entry point group.
