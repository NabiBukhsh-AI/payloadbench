# Security

## Reporting a problem

Please report vulnerabilities privately through **Security > Report a vulnerability** on the GitHub
repository, not in a public issue. Only the latest release receives fixes.

## What to know when using payloadbench

- **Traces can hold private data.** They are the raw output of your tools. The repository's
  `.gitignore` excludes `*.jsonl` and `traces/`; do the same in yours.
- **`evaluate` sends trace content to the provider you choose.** Nothing else in the package sends
  trace content anywhere. Use a local endpoint if the data must not leave your machine.
- **API keys** are read from an environment variable, sent only to the configured base URL, and
  never written to the cache, reports or error messages. `OPENAI_API_KEY` is used only with the
  default base URL; for any other URL, name a variable with `--api-key-env`.
- **The cache** in `.payloadbench/cache` holds model replies, which can quote your data. It does not
  hold prompts. It is safe to delete.
- **`record` starts the command you give it** and runs only the calls you list. Tools can have side
  effects, so list read-only calls. The server sees only a basic set of environment variables plus
  those named with `--env`.
- **Format plugins are code.** Installing a package that registers a `payloadbench.formats` entry
  point runs that code when `payloadbench` starts a measurement.
