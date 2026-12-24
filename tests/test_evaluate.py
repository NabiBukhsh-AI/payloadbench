from __future__ import annotations

import email.utils
import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from payloadbench.config import Config
from payloadbench.errors import BudgetError, ProviderError
from payloadbench.evaluate import Item, ReplyCache, add_accuracy, ask, plan, unique_prompts
from payloadbench.formats import load_formats
from payloadbench.measure import measure
from payloadbench.models import EvaluationInfo, Reply, Report, ToolCall
from payloadbench.providers.fake import FakeProvider
from payloadbench.providers.openai import MAX_RETRIES, OpenAICompatibleProvider
from payloadbench.recommend import apply_recommendations
from payloadbench.report.markdown import render_markdown
from payloadbench.report.terminal import render_terminal

FORMATS = load_formats()
Make = Callable[[str, Any], ToolCall]


def flat_calls(call: Make, count: int = 16) -> list[ToolCall]:
    return [
        call("search", [{"id": n * 100 + i, "title": f"Item {i}", "stock": i} for i in range(9)])
        for n in range(count)
    ]


def prepare(
    calls: list[ToolCall], tokenizer: Any, *, all_variants: bool = False, questions: int = 4
) -> tuple[Report, list[Item]]:
    config = Config()
    report = measure(calls, formats=FORMATS, tokenizer=tokenizer, config=config)
    items = plan(
        calls,
        report,
        formats=FORMATS,
        config=config,
        seed=0,
        calls_per_tool=15,
        questions_per_call=questions,
        all_variants=all_variants,
    )
    return report, items


def finish(report: Report, items: list[Item], replies: dict[str, Reply], tokenizer: Any) -> Report:
    info = EvaluationInfo(model="chars-model", seed=0, calls_per_tool=15, questions_per_call=4)
    graded = add_accuracy(report, items, replies, info=info, tokenizer=tokenizer)
    return apply_recommendations(graded, min_saving=0.05, accuracy_margin=0.05)


def test_variants_get_identical_questions_and_identical_text_is_asked_once(
    call: Make, tokenizer: Any
) -> None:
    calls = flat_calls(call)
    _, items = prepare(calls, tokenizer)
    assert len(items) == 60
    assert {item.call for item in items} == set(range(15))
    assert all(set(item.prompts) == {"json", "current", "toon", "csv"} for item in items)
    for item in items:
        assert {p.split("\nQuestion: ")[1] for p in item.prompts.values()} == {
            f"{item.question.text}\nReply with the value only."
        }
    assert len(unique_prompts(items)) == 180  # current equals json
    assert items == prepare(calls, tokenizer)[1]


def test_prompts_do_not_explain_the_format(call: Make, tokenizer: Any) -> None:
    _, items = prepare(flat_calls(call), tokenizer, all_variants=True)
    for prompt in unique_prompts(items):
        assert not re.search(r"\b(toon|csv|json|format)\b", prompt, re.IGNORECASE)


def test_repeated_payloads_count_as_one_observation(call: Make, tokenizer: Any) -> None:
    _, items = prepare(flat_calls(call, 1) * 30, tokenizer)
    assert {item.call for item in items} == {0}


def test_only_variants_that_could_be_recommended_are_tested(call: Make, tokenizer: Any) -> None:
    calls = [call("t", {"a": {"b": {"c": [n, [n]]}}, "id": n}) for n in range(5)]
    _, items = prepare(calls, tokenizer)
    assert set(items[0].prompts) == {"json", "current"}
    _, items = prepare(calls, tokenizer, all_variants=True)
    assert set(items[0].prompts) == {"json", "current", "json-pretty", "toon"}


def test_cheapest_format_is_rejected_when_the_model_misreads_it(
    call: Make, tokenizer: Any, tmp_path: Path
) -> None:
    calls = flat_calls(call)
    report, items = prepare(calls, tokenizer)
    truth = {p: str(item.question.answer) for item in items for p in item.prompts.values()}

    def model(prompt: str) -> str:
        return "no idea" if "\nid,title,stock\n" in prompt else truth[prompt]

    prompts = unique_prompts(items)
    replies = ask(prompts, FakeProvider(model), ReplyCache(tmp_path), max_requests=500)
    tool = finish(report, items, replies, tokenizer).tools[0]
    sizes = {v.name: v.tokens.total for v in tool.variants if v.tokens}
    assert min(sizes, key=lambda name: sizes[name]) == "csv"
    assert tool.recommendation is not None
    assert (tool.recommendation.status, tool.recommendation.variant) == ("switch", "toon")
    csv = tool.variant("csv")
    assert csv is not None
    assert csv.accuracy is not None
    assert (csv.accuracy.correct, csv.accuracy.difference) == (0, -1)


def test_speed_is_reported_per_variant(call: Make, tokenizer: Any, tmp_path: Path) -> None:
    report, items = prepare(flat_calls(call), tokenizer)

    def model(prompt: str) -> Reply:
        slow = "\nid,title,stock\n" in prompt
        cached = None if slow else 100
        return Reply(
            text="?",
            seconds=2 if slow else 1,
            input_tokens=300,
            cached_tokens=cached,
            output_tokens=5,
        )

    prompts = unique_prompts(items)
    replies = ask(prompts, FakeProvider(model), ReplyCache(tmp_path), max_requests=500)
    done = finish(report, items, replies, tokenizer)
    usage = {v.name: v.usage for v in done.tools[0].variants}
    assert usage["json-pretty"] is None  # not tested
    assert usage["json"]
    assert usage["json"].model_dump() == {
        "requests": 60,
        "median_seconds": 1,
        "p95_seconds": 1,
        "input_tokens": 300,
        "cached_tokens": 100,
        "output_tokens": 5,
    }
    assert "| csv | 2.00 | 2.00 | 300 | - | 5 |" in render_markdown(done)
    terminal = render_terminal(done)
    assert "small differences are noise" in " ".join(terminal.split())
    assert re.search(r"csv +2\.00 +2\.00 +300 +- +5\n", terminal)
    untimed = finish(report, items, {p: Reply(text="?") for p in prompts}, tokenizer)
    assert "Median s" not in render_markdown(untimed) + render_terminal(untimed)


def test_warnings(call: Make, tokenizer: Any) -> None:
    report, items = prepare([call("t", [1, 2])], tokenizer)
    info = EvaluationInfo(model="other", seed=0, calls_per_tool=1, questions_per_call=1)
    warnings = add_accuracy(report, items, {}, info=info, tokenizer=tokenizer).warnings
    assert "chars is not known to be the tokenizer of other" in warnings[0]
    assert "No unambiguous questions could be made for tool 't'" in warnings[1]


def test_interrupted_run_resumes_from_the_cache(tmp_path: Path) -> None:
    prompts = [f"p{n}" for n in range(10)]

    def flaky(prompt: str) -> str:
        if prompt == "p6":
            raise ProviderError("down")
        return prompt.upper()

    first = FakeProvider(flaky)
    with pytest.raises(ProviderError, match="down"):
        ask(prompts, first, ReplyCache(tmp_path), max_requests=10, concurrency=1)
    second = FakeProvider(str.upper)
    replies = ask(prompts, second, ReplyCache(tmp_path), max_requests=10, concurrency=1)
    assert {prompt: reply.text for prompt, reply in replies.items()} == {
        prompt: prompt.upper() for prompt in prompts
    }
    assert set(second.prompts) == set(prompts) - (set(first.prompts) - {"p6"})
    assert len(second.prompts) < 10
    third = FakeProvider(str.upper)
    ask(prompts, third, ReplyCache(tmp_path), max_requests=0)
    assert third.prompts == []


def test_cache_depends_on_the_model_and_survives_damage(tmp_path: Path) -> None:
    cache = ReplyCache(tmp_path)
    one, other = FakeProvider(str.upper, "one"), FakeProvider(str.upper, "other")
    reply = Reply(text="P", seconds=1.5, input_tokens=9, cached_tokens=0)
    cache.put(one, "p", reply)
    assert cache.get(one, "p") == reply
    assert cache.get(other, "p") is None
    for path in tmp_path.glob("*.json"):
        path.write_text('{"reply":"from version 0.1"}', encoding="utf-8")
        assert cache.get(one, "p") == Reply(text="from version 0.1")
        path.write_text('{"reply":', encoding="utf-8")
    assert cache.get(one, "p") is None


def test_max_requests_is_refused_before_anything_is_sent(tmp_path: Path) -> None:
    provider = FakeProvider(str.upper)
    with pytest.raises(BudgetError, match="needs 3 requests, more than --max-requests 2"):
        ask(["a", "b", "c"], provider, ReplyCache(tmp_path), max_requests=2)
    assert provider.prompts == []


def completion(text: Any) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})


class Server:
    """Replays scripted responses and records requests and waits."""

    def __init__(self, *script: Any, **options: Any) -> None:
        self.script = list(script)
        self.requests: list[httpx.Request] = []
        self.waits: list[float] = []
        self.provider = OpenAICompatibleProvider(
            "m",
            **{"base_url": "http://test/v1/", "api_key": "sk-secret", **options},
            transport=httpx.MockTransport(self.handle),
            sleep=self.waits.append,
        )

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        assert isinstance(step, httpx.Response)
        return step


def test_request_has_only_model_and_messages_by_default() -> None:
    server = Server(completion("4"), completion("5"), params={"temperature": 0})
    assert server.provider.complete("2+2?").text == "4"
    request = server.requests[0]
    assert str(request.url) == "http://test/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer sk-secret"
    assert json.loads(request.content) == {
        "model": "m",
        "temperature": 0,
        "messages": [{"role": "user", "content": "2+2?"}],
    }
    plain = Server(completion(None), api_key=None)
    assert plain.provider.complete("x").text == ""
    assert "Authorization" not in plain.requests[0].headers
    assert set(json.loads(plain.requests[0].content)) == {"model", "messages"}


def test_reported_usage() -> None:
    def reply(usage: Any) -> httpx.Response:
        choices = [{"message": {"content": "4"}}]
        return httpx.Response(200, json={"choices": choices, "usage": usage})

    full = {
        "prompt_tokens": 9,
        "completion_tokens": 2,
        "prompt_tokens_details": {"cached_tokens": 8},
    }
    server = Server(
        reply(full), reply({**full, "prompt_tokens_details": None}), reply(None), completion("4")
    )
    got = [server.provider.complete("x") for _ in range(4)]
    counts = [(r.input_tokens, r.cached_tokens, r.output_tokens) for r in got]
    assert counts == [(9, 8, 2), (9, None, 2), (None, None, None), (None, None, None)]
    assert all(r.seconds is not None and 0 <= r.seconds < 5 for r in got)


def test_retries_honour_retry_after() -> None:
    in_a_minute = email.utils.formatdate(time.time() + 60, usegmt=True)
    server = Server(
        httpx.Response(429, headers={"Retry-After": "7"}),
        httpx.Response(503, headers={"Retry-After": in_a_minute}),
        httpx.ConnectError("refused"),
        httpx.Response(500, headers={"Retry-After": "soon"}),
        completion("ok"),
    )
    assert server.provider.complete("x").text == "ok"
    assert server.waits[0] == 7
    assert 50 < server.waits[1] <= 60
    assert 2 <= server.waits[2] <= 4
    assert 4 <= server.waits[3] <= 8


def test_retries_are_bounded() -> None:
    server = Server(*[httpx.Response(500, text="boom")] * (MAX_RETRIES + 1))
    with pytest.raises(ProviderError, match="HTTP 500: boom"):
        server.provider.complete("x")
    assert len(server.requests) == MAX_RETRIES + 1
    patient = Server(httpx.Response(429, headers={"Retry-After": "3600"}))
    with pytest.raises(ProviderError, match="retry after 3600 s"):
        patient.provider.complete("x")
    assert patient.waits == []


def test_each_retry_is_reported_without_leaking_the_key(caplog: pytest.LogCaptureFixture) -> None:
    server = Server(
        httpx.Response(429, headers={"Retry-After": "7"}, text="slow down,\n sk-secret"),
        httpx.ReadTimeout("timed out"),
        completion("ok"),
    )
    assert server.provider.complete("x").text == "ok"
    first, second = caplog.messages
    assert first == "HTTP 429: slow down, [API key]. Retry 1 of 4 in 7 s"
    assert second.startswith("ReadTimeout: timed out. Retry 2 of 4 in ")


def test_client_errors_fail_at_once_without_leaking_the_key() -> None:
    server = Server(httpx.Response(401, text="bad key sk-secret"))
    with pytest.raises(ProviderError) as error:
        server.provider.complete("x")
    assert "bad key [API key]" in str(error.value)
    assert "sk-secret" not in str(error.value)
    assert "sk-secret" not in json.dumps(dict(server.provider.identity))
    assert len(server.requests) == 1


def test_bad_replies_and_options() -> None:
    with pytest.raises(ProviderError, match="not a chat completion"):
        Server(httpx.Response(200, text="<html>")).provider.complete("x")
    with pytest.raises(ProviderError, match="not a chat completion"):
        Server(httpx.Response(200, json={"choices": []})).provider.complete("x")
    with pytest.raises(ProviderError, match="'messages' cannot be overridden"):
        OpenAICompatibleProvider("m", params={"messages": []})
    with pytest.raises(ProviderError, match="cannot be sent"):
        OpenAICompatibleProvider("m", api_key="a\nb")
    with pytest.raises(ProviderError, match="invalid base URL"):
        OpenAICompatibleProvider("m", base_url="localhost:8000").complete("x")
