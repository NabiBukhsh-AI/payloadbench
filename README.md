# payloadbench

Regression testing for the outputs your agent's tools return.

When an agent calls a tool, the result is pasted into the model's context, usually as JSON, and you
pay for every token of it. Other formats or fewer fields may cost less, but they can also cost more
or make the model misread the data, and the right choice differs per tool. `payloadbench` reads
recorded tool calls, measures both effects for each tool, and fails CI when a change makes an output
bigger or harder to read.

"Keep compact JSON" is a normal and frequent answer.

## Quick start

`payloadbench` needs Python 3.11 or later:

```console
pip install payloadbench
payloadbench demo --out demo.jsonl
payloadbench measure demo.jsonl
```

This runs offline, except that `tiktoken` downloads its vocabulary the first time. If it cannot, set
`TIKTOKEN_CACHE_DIR` to a directory that already holds it, or add `--tokenizer approx` for a rough
estimate.

`demo` writes **synthetic** traces, so the numbers below say nothing about your tools. This is part
of the real output of the last command:

```text
search_products
15 calls (7.5% of calls), 8,562 tokens (26.5% of tokens)

 Variant        Total    Mean   Median     p95   vs json   Note
 ──────────────────────────────────────────────────────────────────────────────────────────
 current        8,562   570.8      501     756     +0.0%
 json           8,562   570.8      501     756     +0.0%
 json-pretty   14,520     968      843   1,278    +69.6%   for reference, never recommended
 toon           5,234   348.9      302     462    -38.9%
 csv            4,537   302.5      261     401    -47.0%   loses type information

UNVERIFIED: csv uses 47.0% fewer tokens than compact JSON (302.5 against 570.8 per call), but
reading accuracy was not tested; note that csv loses type information.

list_events
20 calls (10.0% of calls), 6,262 tokens (19.4% of tokens)

 Variant        Total    Mean   Median   p95   vs json   Note
 ──────────────────────────────────────────────────────────────────────────────────────────────────
 current        6,262   313.1    290.5   434     +0.0%
 json           6,262   313.1    290.5   434     +0.0%
 json-pretty   11,318   565.9      524   786    +80.7%   for reference, never recommended
 toon           8,288   414.4    386.5   570    +32.4%
 csv                -       -        -     -         -   not applicable (0/20 calls): records have
                                                         different fields

KEEP: No variant saves at least 5.0% against compact JSON.

All tools: 200 calls, 32,321 tokens as recorded

 Variant        Total   vs json   Note
 ────────────────────────────────────────────────────────
 current       32,321     +0.0%
 json          32,321     +0.0%
 json-pretty   57,366    +77.5%
 toon          32,052     -0.8%
 csv           28,296    -12.5%   3 tools counted as json
```

TOON is 39% smaller for one tool, 32% larger for another, and makes almost no difference overall.
That is why every tool is judged on its own, and why totals are weighted by real call volume.

## Use your own traces

The simplest format is one JSON object per line, where `output` is the exact text the model saw:

```json
{"tool": "list_issues", "output": "[{\"id\":1,\"title\":\"Login fails\"}]"}
```

These are also detected automatically (or choose one with `--source`):

- **OpenAI messages** (`openai`): `{"messages": [...]}` objects, one per file or per line. A result
  that is repeated in later requests as history counts once.
- **OTLP JSON** (`otlp`): spans with `gen_ai.tool.name` and `gen_ai.tool.call.result`. Recording
  results is opt-in in most instrumentation. The OpenTelemetry conventions store JSON results as
  structures, so `current` is their compact form and extra whitespace in the original is lost.

To record from an MCP server, install the extra and list the calls to run. The `examples/` files used
here and below are in [the repository](https://github.com/NabiBukhsh-AI/payloadbench/tree/main/examples):

```console
pip install "payloadbench[mcp]"
payloadbench record --server "python examples/server.py" --call 'list_issues {"state": "open"}' --out traces.jsonl
payloadbench measure traces.jsonl
```

`record` runs only the calls you list, because tools can have side effects. It passes the server only
basic environment variables; add others with `--env NAME`. `--server` also accepts a URL. Those quotes
work in Bash and Zsh; Windows PowerShell 5.1 needs `'list_issues {\"state\": \"open\"}'`.

> [!WARNING]
> Traces can contain private data. Keep them out of version control unless the data is invented.

## Test whether a model can read it

```console
payloadbench evaluate demo.jsonl --model gpt-4o-mini --dry-run
```

```text
360 requests to gpt-4o-mini at https://api.openai.com/v1 (about 135,276 input tokens, counted with tiktoken:o200k_base)
Dry run: nothing was sent
```

Remove `--dry-run` and set `OPENAI_API_KEY` to run it.

> [!IMPORTANT]
> `evaluate` sends the content of your traces to the provider you choose.

- Any OpenAI-compatible endpoint works, including Ollama and vLLM: pass `--base-url`. Your
  `OPENAI_API_KEY` is never sent to another base URL. If that server needs a key, name its variable
  with `--api-key-env`.
- Only `model` and `messages` are sent. Add other fields with `--param`, for example
  `--param temperature=0`.
- A run that needs more than `--max-requests` (500) is refused before anything is sent. Retries of
  failed requests are not counted.
- Replies are cached in `.payloadbench/cache`, so an interrupted run resumes without paying twice.
  Delete the directory to ask again.

### How accuracy is measured

**This measures whether a model can read values out of a payload. It is not a test of full agent
success.**

1. Up to 15 distinct calls per tool are sampled, and up to 4 questions are generated for each: look
   up a field by ID, count records, count records with a value, find the record with the largest
   value, or read a path in a single object. The answers are computed in code. Ambiguous questions,
   such as those involving duplicate IDs, ties or nulls, are skipped.
2. Every variant gets the same questions. The prompt never explains the format.
3. Replies are graded in code. There is no LLM judge.
4. Each variant is compared with compact JSON on identical questions. The 95% interval comes from a
   bootstrap that resamples whole calls, because questions about one payload tend to fail together.
   If a variant loses no question, the lower bound is reduced by `3/n`, since seeing no loss in `n`
   questions does not prove that there is none.

By default, only variants that are cheap enough to be recommended are tested, along with compact
JSON and the recorded text. `--all-variants` tests everything.

### What the advice means

| Status | Meaning |
| --- | --- |
| `SWITCH` | The cheapest variant that saves at least 5% of tokens and whose lower accuracy bound is no worse than -5 points. |
| `KEEP` | Nothing qualifies. Send compact JSON. |
| `UNVERIFIED` | Something is cheaper, but its accuracy was not tested or there is too little data. This is not advice to switch. |

A tool needs at least 5 calls and 20 questions. With the default margin of 5 points, a variant that
loses no question needs 60.

## Fail CI when an output gets worse

```console
payloadbench measure demo.jsonl --format json --out baseline.json
payloadbench gate demo.jsonl --baseline baseline.json
```

```text
Gate passed
Synthetic demo data. These numbers say nothing about real tools.
Tokenizer: tiktoken:o200k_base
Reading accuracy measures whether a model can read values out of a payload. It is not a test of full
agent success.

 Tool              Before   After   Change   Status   Note
 ─────────────────────────────────────────────────────────
 get_user            44.5    44.5    +0.0%     PASS
 list_events        313.1   313.1    +0.0%     PASS
 list_orders        450.7   450.7    +0.0%     PASS
 search_products    570.8   570.8    +0.0%     PASS
```

The gate looks at the text your tools really returned. It fails if a tool's mean tokens per call grow
by more than 10%, or exceed a budget from the config. To gate accuracy too, save the baseline with
`evaluate --format json`, and pass the JSON report of a new `evaluate` run instead of the traces. New
and missing tools are listed but do not fail.

Exit codes: 0 success, 1 gate failure, 2 usage or input error.

[examples/github-workflow.yml](https://github.com/NabiBukhsh-AI/payloadbench/blob/main/examples/github-workflow.yml) is a GitHub Actions workflow to copy.

## Configuration

`payloadbench.toml` in the working directory is read automatically; `--config` names another file.

```toml
[payloadbench]
tokenizer = "tiktoken:o200k_base"
min_saving = 0.05        # a variant must save at least 5% of tokens
accuracy_margin = 0.05   # and lose no more than 5 points of accuracy
max_growth = 0.10        # gate: allowed growth in mean tokens per call

[tools.search_products]
fields = ["id", "name", "price"]
max_tokens_per_call = 800
```

With `fields`, each format is also measured with only those fields kept, as `json+fields`,
`toon+fields` and so on. Dropping fields can save more than changing format, but it removes data, so
check that your agent does not need it. Dotted paths such as `location.city` become one column. If
records sit inside an object, its other keys, such as `next_cursor`, are kept. Try it on the demo:

```console
payloadbench measure demo.jsonl --config examples/payloadbench.toml
```

Tokenizers are `tiktoken:NAME`, `hf:REPO_OR_PATH` (needs `pip install "payloadbench[hf]"`) and `approx`, which is
characters divided by four and is labelled as approximate everywhere. Use the tokenizer of the model
you run: in the demo, `approx` reports that TOON saves 12% on `get_user`, while real tokens show it
costing 1% more.

## Limitations

- Reading accuracy is narrower than agent success. A format can pass here and still change how an
  agent plans.
- Results hold for the model, tokenizer and traces you used. Model answers vary between runs, so read
  the interval and not only the difference.
- Accuracy in the gate compares two separate runs without an interval, so a result near the margin can
  go either way.
- Input tokens only. Latency, prompt caching and output tokens are not measured.
- Plain-text output is counted but cannot be compared across formats. That includes MCP tools that
  return a list as one text block per item, which is what the Python SDK does with a returned `list`.
- CSV cannot represent an empty list, so a tool that sometimes returns one is never advised to use it.
- Formats are tested as model input only. A
  [2026 study](https://arxiv.org/abs/2605.29676) reports that asking models to write TOON collapses
  parallel tool calls for most of them, so this project never does.

## Related tools

| Tool | What it does | Difference |
| --- | --- | --- |
| [TOON CLI](https://github.com/toon-format/toon) | Converts between JSON and TOON. `--stats` estimates the tokens saved for one file. | `payloadbench` uses recorded calls, weights them by volume, tests reading accuracy, and treats keeping JSON as a valid result. |
| [tool-tax](https://github.com/SihyeonJeon/tool-tax) | Estimates what tool *definitions* (schemas) cost in context. | `payloadbench` measures tool *outputs*. The two complement each other. |
| [TERSE](https://github.com/RudsonCarvalho/terse-format) | A compact serialization format for model input. | A format, not a benchmark. It could be added to `payloadbench` as a [plugin](https://github.com/NabiBukhsh-AI/payloadbench/blob/main/CONTRIBUTING.md#worked-example-adding-a-format). |

The design follows what Apify learned from
[adding TOON to their MCP server and removing it again](https://aaif.io/blog/we-added-toon-to-our-mcp-server-then-removed-it):
compare with compact JSON, count tokens and not bytes, weight by call volume, and expect accuracy to
be noisy.

## Roadmap

Not in this version, in no particular order:

- Treating JSON Lines output as structured data
- An interval for accuracy changes in the gate
- Latency and prompt-cache effects
- An async Python API
- A proxy that records live traffic

## Contributing

See [CONTRIBUTING.md](https://github.com/NabiBukhsh-AI/payloadbench/blob/main/CONTRIBUTING.md). Report security problems as described in
[SECURITY.md](https://github.com/NabiBukhsh-AI/payloadbench/blob/main/SECURITY.md). MIT licensed.
