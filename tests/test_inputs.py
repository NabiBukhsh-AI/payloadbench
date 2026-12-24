"""Configuration, tokenizers and trace files."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import tiktoken

from payloadbench.config import Config, load_config
from payloadbench.errors import ConfigError, TokenizerError, TraceError
from payloadbench.sources import load_traces
from payloadbench.tokenizers import load_tokenizer

Write = Callable[..., Path]


def test_native_traces(write: Write) -> None:
    path = write(
        '\ufeff{"tool":"a","output":"[1, 2]"}\n\n{"tool":"b","output":{"k": [1, "é\u2028"]}}\r\n'
    )
    assert [(c.tool, c.output) for c in load_traces(path)] == [
        ("a", "[1, 2]"),
        ("b", '{"k":[1,"é\u2028"]}'),
    ]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('{"tool":"a","output":"x"}\n{"tool":"a",\n', r"traces\.jsonl:2: invalid JSON"),
        ('{"tool":\n{"tool":"a","output":"x"}\n', r"traces\.jsonl:1: invalid JSON"),
        ('{"tool":"a","output":"x"}\n{"tool":"a"}', r"traces\.jsonl:2: expected an object"),
        ('{"tool":"a","output":3}', r'traces\.jsonl:1: "output" must be'),
        ('{"tool":"","output":"x"}', r'traces\.jsonl:1: "tool"'),
        ('{"tool":"\\u001b[31m","output":"x"}', r'traces\.jsonl:1: "tool"'),
        ('{"tool":"a","output":[NaN]}', r"traces\.jsonl: invalid JSON: NaN"),
        ('{\n  "tool": oops\n}', r"traces\.jsonl:2: invalid JSON"),
        ('{"hello":"world"}', r"traces\.jsonl:1: unrecognized trace format"),
        (" \n", r"traces\.jsonl: the file is empty"),
    ],
)
def test_malformed_traces_name_the_file_and_line(write: Write, text: str, message: str) -> None:
    with pytest.raises(TraceError, match=message):
        load_traces(write(text))


def test_unreadable_traces(write: Write, tmp_path: Path) -> None:
    with pytest.raises(TraceError, match="No such file"):
        load_traces(tmp_path / "missing.jsonl")
    with pytest.raises(TraceError, match="unknown source 'nope'"):
        load_traces(write("{}"), "nope")
    binary = tmp_path / "binary.jsonl"
    binary.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(TraceError, match="not UTF-8"):
        load_traces(binary)


def test_config(write: Write) -> None:
    assert load_config() == Config()
    write('[payloadbench]\nmin_saving = 0.1\n[tools.t]\nfields = ["id"]\n', "payloadbench.toml")
    config = load_config()
    assert config.min_saving == 0.1
    assert config.fields_for("t") == ["id"]
    assert config.fields_for("other") == []


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[payloadbench]\nmin_savings = 1", "min_savings"),
        ("[payloadbench]\nmin_saving = 2", "min_saving"),
        ("[payloadbench", "payloadbench.toml"),
        ("[tool.t]\nfields = []", "unknown section tool"),
        ('[tools.t]\nfields = ["a", "a"]', "tools.t.fields"),
        ("[payloadbench.tools.t]", r"\[tools.NAME\]"),
    ],
)
def test_invalid_config(write: Write, text: str, message: str) -> None:
    write(text, "payloadbench.toml")
    with pytest.raises(ConfigError, match=message):
        load_config()


def test_missing_config_file_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="No such file"):
        load_config(tmp_path / "missing.toml")


class FakeEncoding:
    def encode_ordinary(self, text: str) -> list[int]:
        return [0] * len(text.split())


def test_tiktoken(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tiktoken, "get_encoding", lambda name: FakeEncoding())
    tokenizer = load_tokenizer("tiktoken:o200k_base")
    assert tokenizer.count("one <|endoftext|>") == 2
    assert not tokenizer.approximate
    assert tokenizer.belongs_to("gpt-4o-mini")
    assert tokenizer.belongs_to("openai/gpt-4o-mini")
    assert not tokenizer.belongs_to("gpt-4")
    assert not tokenizer.belongs_to("llama3.1")


def test_tiktoken_offline_mentions_the_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    def offline(name: str) -> Any:
        raise ConnectionError("offline")

    monkeypatch.setattr(tiktoken, "get_encoding", offline)
    with pytest.raises(TokenizerError, match="TIKTOKEN_CACHE_DIR"):
        load_tokenizer("tiktoken:o200k_base")


def test_approx_tokenizer() -> None:
    tokenizer = load_tokenizer("approx")
    assert tokenizer.approximate
    assert [tokenizer.count(text) for text in ("", "a", "abcd", "abcde")] == [0, 1, 1, 2]
    assert not tokenizer.belongs_to("gpt-4o")


def test_hugging_face_tokenizer(tmp_path: Path) -> None:
    tokenizers = pytest.importorskip("tokenizers")
    model = tokenizers.models.WordLevel({"a": 0, "b": 1, "?": 2}, unk_token="?")
    built = tokenizers.Tokenizer(model)
    built.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    built.truncation = tokenizers.Truncation(max_length=2)
    built.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load_tokenizer(f"hf:{tmp_path}")
    assert tokenizer.count("a b a") == 3
    assert tokenizer.belongs_to(str(tmp_path))
    assert not tokenizer.belongs_to("gpt-4o")

    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    with pytest.raises(TokenizerError, match="cannot load Hugging Face tokenizer"):
        load_tokenizer(f"hf:{tmp_path}")


@pytest.mark.parametrize("spec", ["nope", "tiktoken", "tiktoken:nope", "hf:", "approx:x"])
def test_unknown_tokenizers(spec: str) -> None:
    with pytest.raises(TokenizerError, match="unknown"):
        load_tokenizer(spec)
