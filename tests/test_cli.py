from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from payloadbench import cli
from payloadbench.models import Report


class Result:
    def __init__(self, code: int, out: str, err: str) -> None:
        self.code = code
        self.out = out
        self.err = err


@pytest.fixture
def run(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    def invoke(*args: str) -> Result:
        monkeypatch.setattr(sys, "argv", ["payloadbench", *args])
        with pytest.raises(SystemExit) as exit_info:
            cli.main()
        captured = capsys.readouterr()
        return Result(int(exit_info.value.code or 0), captured.out, captured.err)

    return invoke


@pytest.fixture
def demo(run) -> str:  # type: ignore[no-untyped-def]
    result = run("demo", "--out", "demo.jsonl")
    assert result.code == 0
    assert "200 synthetic tool calls" in result.err
    return "demo.jsonl"


def test_measure_terminal(run, demo: str) -> None:  # type: ignore[no-untyped-def]
    result = run("measure", demo, "--tokenizer", "approx")
    assert result.code == 0
    assert "Synthetic demo data" in result.out
    assert "approximate" in result.out
    assert "not applicable (0/25 calls)" in result.out


def test_measure_json_to_file(run, demo: str) -> None:  # type: ignore[no-untyped-def]
    result = run("measure", demo, "--tokenizer", "approx", "--format", "json", "--out", "r.json")
    assert result.code == 0
    assert result.out == ""
    data = json.loads(Path("r.json").read_text(encoding="utf-8"))
    assert data["schema_version"] == 1
    assert Report.model_validate(data).overall.calls == 200


def test_input_errors_exit_2(run) -> None:  # type: ignore[no-untyped-def]
    missing = run("measure", "missing.jsonl", "--tokenizer", "approx")
    assert (missing.code, missing.out) == (2, "")
    assert missing.err.startswith("Error: missing.jsonl")
    assert run("measure").code == 2
    assert run("demo", "--out", "no/such/dir/demo.jsonl").code == 2


def test_version_and_module_entry_point() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "payloadbench", "--version"], capture_output=True, text=True
    )
    assert (result.returncode, result.stdout) == (0, "payloadbench 0.1.0\n")
