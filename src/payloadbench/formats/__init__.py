"""Formats a payload can be shown to a model in.

A format is any object that satisfies :class:`Format`. Other packages can add one through the
``payloadbench.formats`` entry point group.
"""

from __future__ import annotations

from importlib.metadata import entry_points
from typing import Protocol

from payloadbench.errors import FormatError, NotApplicableError
from payloadbench.formats.csv import CsvFormat
from payloadbench.formats.json import JsonFormat, PrettyJsonFormat
from payloadbench.formats.toon import ToonFormat
from payloadbench.models import CURRENT
from payloadbench.payload import Json

ENTRY_POINT_GROUP = "payloadbench.formats"


class Format(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def note(self) -> str:
        """What the format loses, shown next to it in reports. Empty when it loses nothing."""

    def encode(self, payload: Json) -> str:
        """Return the text, or raise ``NotApplicableError`` if the payload does not fit."""

    def verify(self, payload: Json, text: str) -> bool:
        """Whether ``text`` still holds the payload, apart from what ``note`` declares lost."""


BUILTIN: tuple[Format, ...] = (JsonFormat(), PrettyJsonFormat(), ToonFormat(), CsvFormat())


def load_formats() -> dict[str, Format]:
    """Built-in formats followed by those registered by other packages."""
    formats: dict[str, Format] = {f.name: f for f in BUILTIN}
    for entry_point in entry_points(group=ENTRY_POINT_GROUP):
        try:
            loaded = entry_point.load()
            plugin: Format = loaded() if isinstance(loaded, type) else loaded
            name = plugin.name
        except Exception as exc:
            raise FormatError(f"cannot load format {entry_point.name!r}: {exc}") from exc
        if name in formats or name == CURRENT or "+" in name:
            raise FormatError(f"format {entry_point.name!r} uses the reserved name {name!r}")
        formats[name] = plugin
    return formats


def encode_checked(fmt: Format, payload: Json) -> str:
    """Encode a payload and prove that nothing undeclared was lost."""
    text = fmt.encode(payload)
    try:
        intact = fmt.verify(payload, text)
    except ValueError as exc:
        raise NotApplicableError(f"output cannot be read back: {exc}") from exc
    if not intact:
        raise NotApplicableError("reading the output back gives different data")
    return text
