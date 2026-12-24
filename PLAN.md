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

## Deviations from the prompt, and why

**Library behaviour**

- `tokenizers` 1.0 removed `Tokenizer.encode`; a tokenizer must be compiled first. The `hf` extra
  therefore requires 1.x. Truncation and padding stored in a `tokenizer.json` are switched off,
  because they would silently cap or inflate counts.
- OTLP results are unwrapped from `value` and `parts`. If both exist, `parts` wins, because it is what
  was sent to the model. The conventions deserialize JSON strings, so for structured results `current`
  is compact JSON and not the original bytes.

**Statistics and advice**

- `-3/n` is applied whenever a variant lost no question, not only when every pair agrees. Otherwise
  one lucky win in 20 questions would look better proven than full agreement. It is subtracted from
  the bootstrap bound, which gives exactly `-3/n` when every pair agrees.
- A variant that lost no question but has too few of them to reach the margin is `unverified`, not
  `keep`: the data is insufficient, not negative. At a 5-point margin, 60 questions are needed, so the
  defaults are 15 calls with 4 questions each.
- By default `evaluate` tests only variants that could be recommended, plus the baseline and the
  recorded text. Testing the others costs money and cannot change the advice. `--all-variants` does it.
- Repeated identical payloads are sampled once, because they are one observation.
- If the recorded output is larger than compact JSON, the reason says to minify it. The three statuses
  alone could not express that.

**Command line**

- `gate` also accepts a JSON report in place of traces. Traces hold no accuracy results, so this is how
  accuracy can be gated.
- Added `--api-key-env`. `OPENAI_API_KEY` is only sent to the default base URL, so that pointing
  `--base-url` at another host does not leak it.
- Added `record --env`, because MCP servers inherit almost no environment and often need a token.
- `record` stops at a tool error and writes nothing. A saved error would look like a small output and
  hide a broken tool.
- Added `max_growth` to the config, for the 10% growth limit.

**Structure**

- Two modules are not in the prompt's layout: `errors.py`, and `payload.py` for JSON parsing,
  comparison and record finding, which formats, projection and questions share.
- There is a provider registry as asked, but no `--provider` option, because there is one real provider.

## Added after 0.1.0

- **JSON Lines** needs two or more objects, each starting on a new line. Lines of bare values are more
  likely to be plain text. This departs from the prompt's parsing rule, because MCP tools built with
  the Python SDK send lists this way.
- **A switch needs a model that can read the baseline.** Below 80% correct with compact JSON the
  advice is `unverified`. The 80% is a judgement, not a measured threshold.
- **The gate's pass rule did not change** when the interval was added. Failing only on proven drops
  could let a real drop through when there are few questions.
- **The gate's interval is unpaired.** A changed tool returns different data, so the two runs can have
  different questions.
- **Speed and caching do not affect the advice.** They depend on load and on the provider, and caching
  makes every format cheaper alike.
- **The proxy** forwards bytes before it looks at replies, and ignores what it cannot read, so a
  recording problem cannot disturb the session. It covers stdio servers only.
- **`aio` runs providers in threads**, so there is one implementation of retries.

## Verified after the build

- `evaluate` against a real model: 360 requests to `claude-haiku-5-5` through Anthropic's
  OpenAI-compatible endpoint, on the synthetic demo traces.
- CI on GitHub: Linux, Windows and macOS with Python 3.11 to 3.14.
- Publishing to PyPI: 0.1.0 was uploaded by the release workflow, then installed from PyPI into a
  clean environment on Windows, where `demo`, `measure` and `record` ran.

- `proxy` with a real MCP client and server: 53 read-only calls to the archived reference GitHub
  server, on public repositories.

## Not verified

- Reading accuracy on real tool output. The real traces were only measured.
- Speed and cached tokens from a real provider. They were tested against a scripted server.

- A complete run against any other provider. The one attempt with Gemini ended in HTTP 503 because
  the model was overloaded.
