# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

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
