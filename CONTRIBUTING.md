# Contributing

## Set up

```console
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev,hf,mcp]"
```

Before opening a pull request, run what CI runs:

```console
ruff check .
ruff format --check .
mypy --strict src
pytest
```

Tests must not use the network or an API key. Use `FakeProvider` for model replies and
`httpx.MockTransport` for HTTP. Never commit real traces; invent the data.

## How the code is organized

- `models.py` holds the data types and imports nothing from the package. `cli.py` is imported by
  nothing but `__main__.py`.
- `measure`, `questions`, `stats`, `recommend` and `gate` are pure: no network, printing or clock, and
  every random choice takes a seed.
- Library code raises exceptions from `errors.py`. Only `cli.py` turns them into messages and exit
  codes.
- `aio.py` holds the async versions. `proxy.py` must never let a recording problem disturb the traffic.
- `Source`, `Format`, `Tokenizer` and `Provider` are small protocols. The registry for each is in the
  `__init__.py` of its package.

Commits follow [Conventional Commits](https://www.conventionalcommits.org/).

## Worked example: adding a format

A format turns a payload into text and can prove that the text still holds the data. You can publish
one as a separate package, without changing `payloadbench`. This one writes a list as JSON Lines.

`payloadbench_jsonl.py`:

```python
import json

from payloadbench.errors import NotApplicableError
from payloadbench.payload import dumps, same


class JsonLinesFormat:
    name = "jsonl"
    note = ""  # what the format loses; shown in reports

    def encode(self, payload):
        if not isinstance(payload, list) or not payload:
            raise NotApplicableError("not a non-empty list")
        return "\n".join(dumps(item) for item in payload)

    def verify(self, payload, text):
        return same([json.loads(line) for line in text.split("\n")], payload)
```

`pyproject.toml`:

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "payloadbench-jsonl"
version = "0.1.0"
dependencies = ["payloadbench"]

[project.entry-points."payloadbench.formats"]
jsonl = "payloadbench_jsonl:JsonLinesFormat"

[tool.hatch.build.targets.wheel]
only-include = ["payloadbench_jsonl.py"]
```

Install it next to `payloadbench` with `pip install .`, and `jsonl` appears in every report,
including as `jsonl+fields` for tools with configured fields.

- Raise `NotApplicableError` for any payload the format cannot hold. Never drop data silently.
- `verify` decides whether a variant counts. If the format loses something by design, say so in `note`
  and check everything else, as `formats/csv.py` does.
- Names must be new, and cannot be `current` or contain `+`.

To propose a built-in format instead, add the class under `src/payloadbench/formats/`, add it to
`BUILTIN` in `formats/__init__.py`, and add its name to `test_lossless_formats_round_trip`. Built-in
formats should have a specification and a maintained Python library.
