"""Trace loaders. A source turns the JSON documents of a trace file into tool calls."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import NamedTuple, Protocol

from payloadbench.errors import TraceError
from payloadbench.models import ToolCall
from payloadbench.payload import Json
from payloadbench.sources.native import NativeSource
from payloadbench.sources.openai import OpenAISource
from payloadbench.sources.otlp import OtlpSource


class Document(NamedTuple):
    """A JSON document and the line of the file it starts on."""

    line: int
    data: Json


class Source(Protocol):
    @property
    def name(self) -> str: ...

    def matches(self, data: Json) -> bool:
        """Whether a file whose first document is ``data`` belongs to this source."""

    def load(self, documents: Iterable[tuple[int, Json]]) -> Iterator[ToolCall]:
        """Yield tool calls, raising ``TraceError`` with the line of a malformed document."""


SOURCES: dict[str, Source] = {s.name: s for s in (NativeSource(), OtlpSource(), OpenAISource())}


def load_traces(path: Path, source: str | None = None) -> list[ToolCall]:
    """Load every tool call in ``path``, detecting the source type unless it is given."""
    if source is not None and source not in SOURCES:
        raise TraceError(f"unknown source {source!r}: use one of {', '.join(SOURCES)}")
    try:
        documents = read_documents(path)
        loader = SOURCES[source] if source else _detect(documents)
        calls = list(loader.load(documents))
        if not calls:
            raise TraceError(f"no tool calls found (read as {loader.name})")
    except TraceError as exc:
        where = f"{path}:{exc.line}" if exc.line else str(path)
        raise TraceError(f"{where}: {exc.message}", exc.line) from exc
    return calls


def _detect(documents: Sequence[Document]) -> Source:
    first = documents[0]
    for source in SOURCES.values():
        if source.matches(first.data):
            return source
    raise TraceError(
        f"unrecognized trace format; choose one with --source ({', '.join(SOURCES)})", first.line
    )


def _reject_constant(name: str) -> Json:
    raise ValueError(f"{name} is not valid JSON")


def _parse(text: str) -> Json:
    return json.loads(text, parse_constant=_reject_constant)


def _parses(text: str) -> bool:
    try:
        _parse(text)
    except ValueError:
        return False
    return True


def read_documents(path: Path) -> list[Document]:
    """Read a file holding either one JSON document or one document per line."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise TraceError(exc.strerror or str(exc)) from exc
    except UnicodeDecodeError as exc:
        raise TraceError(f"not UTF-8 text: {exc.reason}") from exc
    # Not splitlines(): it also splits on characters such as U+2028, which JSON strings may hold.
    lines = [(n, line) for n, line in enumerate(text.split("\n"), 1) if line.strip()]
    if not lines:
        raise TraceError("the file is empty")
    try:
        return [Document(lines[0][0], _parse(text))]
    except ValueError as exc:
        failure = exc
    if any(_parses(line) for _, line in lines[:2]):  # two, so a broken first line is reported
        documents = []
        for number, line in lines:
            try:
                documents.append(Document(number, _parse(line)))
            except ValueError as exc:
                raise TraceError(f"invalid JSON: {exc}", number) from exc
        return documents
    if isinstance(failure, json.JSONDecodeError):
        raise TraceError(f"invalid JSON: {failure.msg}", failure.lineno) from failure
    raise TraceError(f"invalid JSON: {failure}") from failure
