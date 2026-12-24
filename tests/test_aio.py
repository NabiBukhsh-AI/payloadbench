from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path

import pytest

from payloadbench import aio
from payloadbench.config import Config
from payloadbench.errors import BudgetError, ProviderError, RecordError
from payloadbench.evaluate import ReplyCache
from payloadbench.models import ToolCall
from payloadbench.providers.fake import FakeProvider
from payloadbench.record import PlannedCall

CONFIG = Config(tokenizer="approx")


def test_evaluate_matches_the_command_line_steps(tmp_path: Path) -> None:
    rows = [[{"id": n * 100 + i, "stock": i} for i in range(9)] for n in range(3)]
    calls = [ToolCall(tool="search", output=json.dumps(row)) for row in rows]
    provider = FakeProvider(lambda prompt: "no idea", "fake-model")
    seen: list[None] = []

    async def main() -> None:
        report = await aio.evaluate(
            calls,
            provider,
            config=CONFIG,
            cache_dir=tmp_path,
            on_reply=lambda: seen.append(None),
        )
        assert report.evaluation
        assert report.evaluation.model == "fake-model"
        accuracy = report.tools[0].variants[0].accuracy
        assert accuracy
        assert (accuracy.questions, accuracy.correct) == (12, 0)
        assert report.tools[0].recommendation
        assert len(seen) == len(provider.prompts)
        sent = len(provider.prompts)
        await aio.evaluate(calls, provider, config=CONFIG, cache_dir=tmp_path, max_requests=0)
        assert len(provider.prompts) == sent
        with pytest.raises(BudgetError):
            await aio.evaluate(calls, provider, config=CONFIG, max_requests=1)

    asyncio.run(main())


def test_the_event_loop_keeps_running_and_an_error_stops_the_rest(tmp_path: Path) -> None:
    release = threading.Event()

    def model(prompt: str) -> str:
        assert release.wait(10)  # only another task can end this
        raise ProviderError("down")

    provider = FakeProvider(model)

    async def main() -> None:
        prompts = [f"p{n}" for n in range(20)]
        cache = ReplyCache(tmp_path)
        work = asyncio.create_task(aio.ask(prompts, provider, cache, max_requests=20))
        while len(provider.prompts) < 4:
            await asyncio.sleep(0.01)
        release.set()
        with pytest.raises(ProviderError, match="down"):
            await work

    asyncio.run(main())
    assert len(provider.prompts) == 4


def test_cancelling_sends_nothing_more_but_keeps_paid_replies(tmp_path: Path) -> None:
    release = threading.Event()

    def model(prompt: str) -> str:
        assert release.wait(10)
        return "paid"

    provider = FakeProvider(model)
    cache = ReplyCache(tmp_path)

    async def main() -> None:
        prompts = [f"p{n}" for n in range(20)]
        work = asyncio.create_task(aio.ask(prompts, provider, cache, max_requests=20))
        while len(provider.prompts) < 4:
            await asyncio.sleep(0.01)
        work.cancel()
        with pytest.raises(asyncio.CancelledError):
            await work
        release.set()
        while len(list(tmp_path.glob("*.json"))) < 4:
            await asyncio.sleep(0.01)

    asyncio.run(asyncio.wait_for(main(), 20))
    assert len(provider.prompts) == 4


def test_record_inside_a_running_loop() -> None:
    """The real recording is tested through ``record``, which only wraps this."""
    pytest.importorskip("mcp")
    with pytest.raises(RecordError, match="command is empty"):
        asyncio.run(aio.record(" ", [PlannedCall("list_issues", {})]))
