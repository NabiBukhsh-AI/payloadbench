# Plan

`payloadbench` measures what a tool's recorded output costs in tokens, checks whether a model
can still read it in other formats, and fails CI when a tool's output gets worse.

## Milestones

| # | Scope | Done when |
|---|---|---|
| 1 | Models, native source, formats, tokenizers, `demo`, `measure`, terminal and JSON reports | checks pass |
| 2 | Questions, provider, cache, statistics, recommendation, `evaluate` | checks pass |
| 3 | `gate`, Markdown report, example workflow for users | checks pass |
| 4 | OpenAI and OTLP sources, field projection, MCP `record` | checks pass |
| 5 | Docs, repository CI, packaging | definition of done holds |

Checks: `ruff check`, `ruff format --check`, `mypy --strict src`, `pytest`.

## Library facts verified against the installed versions

- `toon-format` 1.2.0: `encode(obj, *, indent_size=2, delimiter=",")` and
  `decode(text, *, strict=True)` are as described. It writes the JSON number `1.0` as `1`, encodes
  `{}` as an empty document, and rejects unpaired surrogates with `ValueError`.
- `mcp` 2.4.1: `mcp.Client` accepts `StdioServerParameters` or a URL. A stdio server only inherits a
  short list of environment variables.
- `tiktoken` 0.14.0: `encode_ordinary` treats text such as `<|endoftext|>` as plain text, which is
  what we want for tool output.
- OpenTelemetry's GenAI conventions moved to their own repository. The attribute names are
  unchanged, but `gen_ai.tool.call.result` is now a structured value that wraps the result in
  `value`, `parts`, or both. Older instrumentation writes a plain string. Both are read.

## Design decisions the prompt left open

- **Records.** A payload has records when it is a list of objects, or an object in which exactly one
  value is a list of objects (a page such as `{"total": 87, "items": [...]}`).
- **Numbers** are compared as JSON numbers, so `1` and `1.0` are equal but `1` and `true` are not.
- **Text calls.** A tool's recorded size covers every call. Variants are compared over the
  structured calls only, so all variants of a tool are measured on the same calls.
- **Partly applicable variants** show how many calls they cover but no token figures, because a
  total over fewer calls is not comparable.
- **Projection keeps the other keys of a page** such as `next_cursor`. Dropping them silently could
  break pagination, and keeping them can only understate the saving.

## Deviations from the prompt

See the end of this file; updated as they come up.
