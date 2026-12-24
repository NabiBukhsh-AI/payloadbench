"""Asks a model questions about each variant, grades the answers and caches replies."""

from __future__ import annotations

import hashlib
import json
import os
import random
import statistics
import tempfile
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import NamedTuple

from payloadbench.config import Config
from payloadbench.errors import BudgetError, NotApplicableError
from payloadbench.formats import Format
from payloadbench.measure import nearest_rank, render_variants
from payloadbench.models import (
    BASELINE,
    CURRENT,
    Accuracy,
    EvaluationInfo,
    Reply,
    Report,
    ToolCall,
    ToolReport,
    Usage,
)
from payloadbench.payload import parse_output
from payloadbench.projection import project
from payloadbench.providers import Provider
from payloadbench.questions import Question, grade, make_questions
from payloadbench.recommend import candidates
from payloadbench.stats import compare
from payloadbench.tokenizers import Tokenizer

PROMPT = """\
Here is the output of a tool call:

{payload}

Question: {question}
Reply with the value only."""


class Item(NamedTuple):
    """One question about one tool call, with the prompt for every variant under test."""

    tool: str
    call: int
    question: Question
    prompts: dict[str, str]


class ReplyCache:
    """Replies on disk, keyed by everything that affects them. Holds no prompts and no keys."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def _path(self, provider: Provider, prompt: str) -> Path:
        identity = json.dumps({**provider.identity, "prompt": prompt}, sort_keys=True)
        return self._directory / f"{hashlib.sha256(identity.encode()).hexdigest()}.json"

    def get(self, provider: Provider, prompt: str) -> Reply | None:
        try:
            data = json.loads(self._path(provider, prompt).read_text(encoding="utf-8"))
            return Reply.model_validate({"text": data["reply"], **data})
        except (OSError, ValueError, LookupError, TypeError):
            return None  # missing or damaged: ask again

    def put(self, provider: Provider, prompt: str, reply: Reply) -> None:
        self._directory.mkdir(parents=True, exist_ok=True)
        ignore = self._directory / ".gitignore"
        if not ignore.exists():
            ignore.write_text("*\n", encoding="utf-8")  # replies can quote private data
        # Write then rename, so that an interrupted run never leaves half a file behind.
        handle, name = tempfile.mkstemp(dir=self._directory, suffix=".tmp")
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            file.write(json.dumps({"reply": reply.text, **reply.model_dump(exclude={"text"})}))
        os.replace(name, self._path(provider, prompt))


def plan(
    calls: Sequence[ToolCall],
    report: Report,
    *,
    formats: Mapping[str, Format],
    config: Config,
    seed: int,
    calls_per_tool: int,
    questions_per_call: int,
    all_variants: bool = False,
) -> list[Item]:
    """Choose calls and questions. Every variant of a tool gets the same questions.

    Only variants whose result could change the advice are included, unless ``all_variants`` is
    set: the baseline, the recorded text and those that are cheap enough to recommend.
    """
    items = []
    for tool in report.tools:
        fields = config.fields_for(tool.tool)
        names = _variants_to_test(tool, config, all_variants)
        # Repeated payloads would count one observation several times.
        outputs = list(dict.fromkeys(call.output for call in calls if call.tool == tool.tool))
        rng = random.Random(f"{seed}:{tool.tool}")
        rng.shuffle(outputs)
        used = 0
        for output in outputs:
            if used == calls_per_tool:
                break
            structured, payload = parse_output(output)
            if not structured:
                continue
            try:
                # Asking about the kept fields only lets every variant answer every question.
                visible = project(payload, fields) if fields else payload
            except NotApplicableError:
                continue
            questions = make_questions(visible, rng=rng, limit=questions_per_call)
            if not questions:
                continue
            call = ToolCall(tool=tool.tool, output=output)
            rendered = render_variants(call, payload, formats, fields)
            for question in questions:
                prompts = {
                    name: PROMPT.format(payload=rendered[name].text, question=question.text)
                    for name in names
                }
                items.append(Item(tool.tool, used, question, prompts))
            used += 1
    return items


def _variants_to_test(tool: ToolReport, config: Config, all_variants: bool) -> list[str]:
    if all_variants:
        return [variant.name for variant in tool.variants if variant.tokens]
    return [BASELINE, CURRENT, *(v.name for v in candidates(tool, config.min_saving))]


def unique_prompts(items: Sequence[Item]) -> list[str]:
    """Identical text is only asked about once, for example when a tool already sends json."""
    return list(dict.fromkeys(prompt for item in items for prompt in item.prompts.values()))


def check_budget(requests: int, max_requests: int) -> None:
    if requests > max_requests:
        raise BudgetError(
            f"this needs {requests} requests, more than --max-requests {max_requests}. Raise the "
            "limit, or lower --calls-per-tool or --questions-per-call"
        )


def split_cached(
    prompts: Sequence[str], provider: Provider, cache: ReplyCache
) -> tuple[dict[str, Reply], list[str]]:
    """The replies already on disk, and the prompts that still have to be sent."""
    replies = {}
    pending = []
    for prompt in prompts:
        cached = cache.get(provider, prompt)
        if cached is None:
            pending.append(prompt)
        else:
            replies[prompt] = cached
    return replies, pending


def sender(provider: Provider, cache: ReplyCache) -> Callable[[str], Reply]:
    """A function for worker threads that stores each reply and stops spending after a failure."""
    failures: list[Exception] = []

    def send(prompt: str) -> Reply:
        if failures:
            raise failures[0]
        try:
            reply = provider.complete(prompt)
        except Exception as exc:
            failures.append(exc)
            raise
        cache.put(provider, prompt, reply)
        return reply

    return send


def ask(
    prompts: Sequence[str],
    provider: Provider,
    cache: ReplyCache,
    *,
    max_requests: int,
    concurrency: int = 4,
    on_reply: Callable[[], None] = lambda: None,
) -> dict[str, Reply]:
    """Reply to every prompt, using the cache first and storing each new reply at once."""
    replies, pending = split_cached(prompts, provider, cache)
    check_budget(len(pending), max_requests)

    send = sender(provider, cache)
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {pool.submit(send, prompt): prompt for prompt in pending}
        try:
            for future in as_completed(futures):
                replies[futures[future]] = future.result()
                on_reply()
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    return replies


def add_accuracy(
    report: Report,
    items: Sequence[Item],
    replies: Mapping[str, Reply],
    *,
    info: EvaluationInfo,
    tokenizer: Tokenizer,
) -> Report:
    """Grade the replies and attach paired results to every variant that was tested."""
    tools = []
    warnings = list(report.warnings)
    if not tokenizer.belongs_to(info.model):
        warnings.append(
            f"{tokenizer.name} is not known to be the tokenizer of {info.model}, "
            "so token counts for that model may differ."
        )
    for tool in report.tools:
        own = [item for item in items if item.tool == tool.tool]
        if tool.variants and not own:
            warnings.append(f"No unambiguous questions could be made for tool {tool.tool!r}.")
        variants = [
            variant.model_copy(
                update={
                    "accuracy": _grade(own, variant.name, replies, info.seed),
                    "usage": _usage(own, variant.name, replies),
                }
            )
            for variant in tool.variants
        ]
        tools.append(tool.model_copy(update={"variants": variants}))
    return report.model_copy(update={"tools": tools, "warnings": warnings, "evaluation": info})


def _grade(
    items: Sequence[Item], variant: str, replies: Mapping[str, Reply], seed: int
) -> Accuracy | None:
    by_call: dict[int, list[tuple[bool, bool]]] = {}
    for item in items:
        if variant not in item.prompts:
            return None
        baseline, tested = (
            grade(replies[item.prompts[name]].text, item.question.answer)
            for name in (BASELINE, variant)
        )
        by_call.setdefault(item.call, []).append((baseline, tested))
    return compare(list(by_call.values()), seed=seed) if by_call else None


def _usage(items: Sequence[Item], variant: str, replies: Mapping[str, Reply]) -> Usage | None:
    prompts = dict.fromkeys(item.prompts[variant] for item in items if variant in item.prompts)
    # Replies cached by version 0.1 have no timing.
    timed = [reply for prompt in prompts if (reply := replies[prompt]).seconds is not None]
    if not timed:
        return None
    seconds = sorted(reply.seconds or 0.0 for reply in timed)
    return Usage(
        requests=len(timed),
        median_seconds=statistics.median(seconds),
        p95_seconds=seconds[nearest_rank(0.95, len(seconds))],
        input_tokens=_mean([reply.input_tokens for reply in timed]),
        cached_tokens=_mean([reply.cached_tokens for reply in timed]),
        output_tokens=_mean([reply.output_tokens for reply in timed]),
    )


def _mean(counts: Sequence[int | None]) -> float | None:
    known = [count for count in counts if count is not None]
    return statistics.fmean(known) if len(known) == len(counts) else None
