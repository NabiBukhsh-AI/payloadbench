"""The library for programs that already run an event loop.

``measure``, ``apply_recommendations`` and ``compare_with_baseline`` do no I/O, so they have no
async version: call them directly, or through ``asyncio.to_thread`` for large traces.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from payloadbench.config import Config
from payloadbench.evaluate import (
    ReplyCache,
    add_accuracy,
    check_budget,
    plan,
    sender,
    split_cached,
    unique_prompts,
)
from payloadbench.formats import load_formats
from payloadbench.measure import measure
from payloadbench.models import EvaluationInfo, Reply, Report, ToolCall
from payloadbench.providers import Provider
from payloadbench.recommend import apply_recommendations
from payloadbench.record import record_async as record
from payloadbench.tokenizers import load_tokenizer

__all__ = ["ask", "evaluate", "record"]


async def evaluate(
    calls: Iterable[ToolCall],
    provider: Provider,
    *,
    config: Config | None = None,
    seed: int = 0,
    calls_per_tool: int = 15,
    questions_per_call: int = 4,
    all_variants: bool = False,
    max_requests: int = 500,
    concurrency: int = 4,
    cache_dir: Path = Path(".payloadbench/cache"),
    on_reply: Callable[[], None] = lambda: None,
) -> Report:
    """What ``payloadbench evaluate`` does. Sends the content of ``calls`` to the provider."""
    settings = config or Config()
    calls = list(calls)
    info = EvaluationInfo(
        model=str(provider.identity["model"]),
        seed=seed,
        calls_per_tool=calls_per_tool,
        questions_per_call=questions_per_call,
    )
    formats = load_formats()
    # Counting tokens takes long enough on large traces to stall other tasks.
    tokenizer = await asyncio.to_thread(load_tokenizer, settings.tokenizer)
    report = await asyncio.to_thread(
        measure, calls, formats=formats, tokenizer=tokenizer, config=settings
    )
    items = await asyncio.to_thread(
        plan,
        calls,
        report,
        formats=formats,
        config=settings,
        seed=seed,
        calls_per_tool=calls_per_tool,
        questions_per_call=questions_per_call,
        all_variants=all_variants,
    )
    replies = await ask(
        unique_prompts(items),
        provider,
        ReplyCache(cache_dir),
        max_requests=max_requests,
        concurrency=concurrency,
        on_reply=on_reply,
    )
    report = add_accuracy(report, items, replies, info=info, tokenizer=tokenizer)
    return apply_recommendations(
        report, min_saving=settings.min_saving, accuracy_margin=settings.accuracy_margin
    )


async def ask(
    prompts: Sequence[str],
    provider: Provider,
    cache: ReplyCache,
    *,
    max_requests: int,
    concurrency: int = 4,
    on_reply: Callable[[], None] = lambda: None,
) -> dict[str, Reply]:
    """Reply to every prompt, using the cache first and storing each new reply at once.

    After an error or a cancellation nothing more is sent. Requests that are already under way
    finish in the background, and their replies are still cached.
    """
    replies, pending = split_cached(prompts, provider, cache)
    check_budget(len(pending), max_requests)
    loop = asyncio.get_running_loop()
    pool = ThreadPoolExecutor(max_workers=concurrency)
    send = sender(provider, cache)

    async def one(prompt: str) -> None:
        replies[prompt] = await loop.run_in_executor(pool, send, prompt)
        on_reply()

    try:
        await asyncio.gather(*map(one, pending))
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return replies
