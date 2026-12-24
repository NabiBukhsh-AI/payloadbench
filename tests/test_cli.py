from __future__ import annotations

import json
import re
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from payloadbench import cli
from payloadbench.models import Report, ToolCall
from payloadbench.providers import PROVIDERS
from payloadbench.providers.fake import FakeProvider
from payloadbench.record import PlannedCall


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


@pytest.fixture
def small(demo: str) -> str:
    """The first calls of the demo, to keep the slower commands quick to test."""
    lines = Path(demo).read_text(encoding="utf-8").splitlines(keepends=True)
    Path("small.jsonl").write_text("".join(lines[:30]), encoding="utf-8")
    return "small.jsonl"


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


def test_version_and_module_entry_point(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "argv", ["payloadbench", "--version"])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("payloadbench", run_name="__main__")
    assert exit_info.value.code == 0
    assert capsys.readouterr().out == "payloadbench 0.1.0\n"


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> FakeProvider:
    fake = FakeProvider(lambda prompt: "42")
    monkeypatch.setitem(PROVIDERS, "openai", lambda model, **options: fake)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-unused")
    return fake


def test_dry_run_makes_no_requests(run, small: str, provider: FakeProvider) -> None:  # type: ignore[no-untyped-def]
    args = ("evaluate", small, "--model", "m", "--tokenizer", "approx", "--dry-run")
    result = run(*args)
    assert (result.code, result.out) == (0, "")
    assert re.search(r"\d+ requests to m at .* \(about [\d,]+ input tokens", result.err)
    assert "nothing was sent" in result.err
    assert "would be refused" in run(*args, "--max-requests", "1").err
    assert provider.prompts == []


def test_evaluate_refuses_to_exceed_max_requests(run, small: str, provider: FakeProvider) -> None:  # type: ignore[no-untyped-def]
    options = ("--model", "m", "--tokenizer", "approx", "--max-requests", "3")
    result = run("evaluate", small, *options)
    assert result.code == 2
    assert "more than --max-requests 3" in result.err
    assert provider.prompts == []


def test_evaluate_needs_a_key_only_for_the_default_url(run, small: str) -> None:  # type: ignore[no-untyped-def]
    result = run("evaluate", small, "--model", "m", "--tokenizer", "approx")
    assert result.code == 2
    assert "set OPENAI_API_KEY" in result.err


def test_the_openai_key_is_never_sent_to_another_host(
    run,
    small: str,
    monkeypatch: pytest.MonkeyPatch,  # type: ignore[no-untyped-def]
) -> None:
    seen = {}

    def capture(model: str, **options: object) -> FakeProvider:
        seen.update(options)
        return FakeProvider(str)

    monkeypatch.setitem(PROVIDERS, "openai", capture)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    args = ("evaluate", small, "--model", "m", "--tokenizer", "approx", "--dry-run")
    run(*args, "--base-url", "http://elsewhere/v1", "--param", "top_p=0.5", "--param", "user=ann")
    assert seen["api_key"] is None
    assert seen["params"] == {"top_p": 0.5, "user": "ann"}
    run(*args)
    assert seen["api_key"] == "sk-secret"
    assert run(*args, "--param", "oops").code == 2


def test_evaluate_reports_accuracy(run, small: str, provider: FakeProvider) -> None:  # type: ignore[no-untyped-def]
    args = ("evaluate", small, "--model", "m", "--tokenizer", "approx")
    result = run(*args)
    assert result.code == 0
    assert "It is not a test of full agent success." in " ".join(result.out.split())
    assert "approx is not known to be the tokenizer of m" in " ".join(result.out.split())
    assert "95% interval" in result.out
    sent = len(provider.prompts)
    assert sent > 0
    again = run(*args, "--format", "json")
    assert len(provider.prompts) == sent  # everything came from the cache
    assert json.loads(again.out)["evaluation"]["model"] == "m"


def test_gate_exit_codes(run, small: str) -> None:  # type: ignore[no-untyped-def]
    approx = ("--tokenizer", "approx")
    run("measure", small, *approx, "--format", "json", "--out", "base.json")
    passed = run("gate", small, "--baseline", "base.json", *approx)
    assert passed.code == 0
    assert "Gate passed" in passed.out

    grown = Path(small).read_text(encoding="utf-8").replace('"output":"', '"output":"' + " " * 900)
    Path("grown.jsonl").write_text(grown, encoding="utf-8")
    failed = run("gate", "grown.jsonl", "--baseline", "base.json", *approx, "--format", "markdown")
    assert failed.code == 1
    assert failed.out.startswith("## Gate failed: 4 tools got worse")

    assert run("gate", small, "--baseline", "missing.json", *approx).code == 2
    assert run("gate", "base.json", "--baseline", "base.json").code == 0  # a saved report


def test_proxy_command(tmp_path: Path) -> None:
    server = """
import json, sys
for line in sys.stdin:
    content = [{"type": "text", "text": "--out"}]
    print(json.dumps({"id": json.loads(line)["id"], "result": {"content": content}}), flush=True)
sys.exit(4)
"""
    # A real process, because the proxy works on the real standard streams. It waits longer than
    # usual for the server, which a busy machine can need seconds to start.
    patient = "import payloadbench.proxy as p; p._GRACE = 50; import payloadbench.__main__"
    done = subprocess.run(
        [
            *(sys.executable, "-c", patient, "proxy", "--out", "t.jsonl", "--"),
            *(sys.executable, "-c", server, "--out", "for the server"),
        ],
        input=b'{"id":1,"method":"tools/call","params":{"name":"a"}}\n',
        capture_output=True,
        cwd=tmp_path,
        timeout=60,
        check=False,
    )
    assert done.returncode == 4
    assert json.loads(done.stdout)["id"] == 1
    assert b"Added 1 tool call to t.jsonl" in done.stderr
    assert (tmp_path / "t.jsonl").read_bytes() == b'{"tool":"a","output":"--out"}\n'


def test_record_writes_traces(run, monkeypatch: pytest.MonkeyPatch) -> None:  # type: ignore[no-untyped-def]
    seen = {}

    def fake(server: str, calls: list[PlannedCall], env: dict[str, str]) -> list[ToolCall]:
        seen.update(server=server, env=env)
        return [
            ToolCall(tool=call.tool, output='{"é": 1}' if call.arguments else "text")
            for call in calls
        ]

    monkeypatch.setattr(cli, "record_calls", fake)
    monkeypatch.setenv("TOKEN", "t")
    args = ("record", "--server", "python s.py", "--call", 'a {"x": 1}', "--call", "b")
    result = run(*args, "--env", "TOKEN", "--out", "t.jsonl")
    assert result.code == 0
    assert "private data" in result.err
    assert "only their size can be tracked: b\n" in result.err
    assert seen == {"server": "python s.py", "env": {"TOKEN": "t"}}
    lines = Path("t.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [
        {"tool": "a", "output": '{"é": 1}'},
        {"tool": "b", "output": "text"},
    ]
    assert run(*args, "--env", "NOT_SET", "--out", "t.jsonl").code == 2
    assert run("record", "--server", "s", "--call", "a [", "--out", "t.jsonl").code == 2
