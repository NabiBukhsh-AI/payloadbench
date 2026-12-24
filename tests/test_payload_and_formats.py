from __future__ import annotations

from typing import Any

import pytest

from payloadbench import formats as formats_module
from payloadbench.errors import FormatError, NotApplicableError
from payloadbench.formats import encode_checked, load_formats
from payloadbench.payload import dumps, find_records, loads, parse_output, same

FORMATS = load_formats()

AWKWARD = [
    [],
    {},
    None,
    [[]],
    [{}],
    {"a": None, "b": [], "c": {}},
    {"text": "日本語 🎉 é"},
    {"text": 'commas, "quotes"\nand\r\nnewlines\ttabs \\ slashes'},
    {"text": " padded "},
    {"text": ""},
    [{"id": "007", "n": "1e5", "b": "true", "z": "null", "neg": "-1"}],
    [{"note": "[3]{id,name}:"}, {"note": "- item"}, {"note": "key: value"}],
    [{"id": 1, "tags": ["a", "b"]}, {"id": 2, "tags": []}],
    [{"id": 1}, {"name": "x"}],
    {"nested": {"list": [{"a": {"b": [1, [2, 3]]}}]}},
    {"big": 12345678901234567890, "small": 1e-7, "float": 1.0},
    [True, False, 1, 0],
    {"a.b": 1, "a": {"b": 2}},
]


@pytest.mark.parametrize("name", ["json", "json-pretty", "toon"])
@pytest.mark.parametrize("payload", AWKWARD, ids=repr)
def test_lossless_formats_round_trip(name: str, payload: Any) -> None:
    encode_checked(FORMATS[name], payload)  # raises if reading the text back differs


def test_json_baseline_is_compact_and_keeps_unicode() -> None:
    assert FORMATS["json"].encode({"a": [1, "é"]}) == '{"a":[1,"é"]}'


def test_unpaired_surrogate_is_escaped_in_json_and_refused_by_toon() -> None:
    payload = loads('{"a":"\\ud83d"}')
    assert encode_checked(FORMATS["json"], payload) == '{"a":"\\ud83d"}'
    with pytest.raises(NotApplicableError, match="surrogate"):
        encode_checked(FORMATS["toon"], payload)


def test_json_equality_separates_booleans_from_numbers() -> None:
    assert same({"a": 1.0, "b": [2]}, {"b": [2.0], "a": 1})
    assert not same([True], [1])
    assert not same([0], [False])
    assert not same([1], ["1"])
    assert not same({"a": None}, {})


def test_csv_encodes_lists_of_flat_records() -> None:
    rows = [
        {"id": 1, "name": "Ada, B.", "ok": True, "score": None},
        {"id": 2, "name": 'say "hi"\nthere', "ok": False, "score": 1.5},
    ]
    expected = 'id,name,ok,score\n1,"Ada, B.",true,\n2,"say ""hi""\nthere",false,1.5\n'
    assert encode_checked(FORMATS["csv"], rows) == expected
    assert encode_checked(FORMATS["csv"], {"items": rows}) == expected


@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        ([{"id": 1, "tags": ["a"]}], "nested"),
        ([{"id": 1, "city": {"name": "Oslo"}}], "nested"),
        ([{"id": 1}, {"id": 2, "extra": 3}], "different fields"),
        ([{"id": 1}, 2], "not a list of records"),
        ([1, 2], "not a list of records"),
        ({"id": 1}, "not a list of records"),
        ({"items": [{"id": 1}], "next": "abc"}, "other keys"),
        ([], "not a list of records"),
        ([{}], "no fields"),
        ("text", "not a list of records"),
    ],
)
def test_csv_refuses_other_shapes(payload: Any, reason: str) -> None:
    with pytest.raises(NotApplicableError, match=reason):
        FORMATS["csv"].encode(payload)


def test_a_format_that_loses_data_is_not_applicable() -> None:
    class Lossy:
        name = "lossy"
        note = ""

        def encode(self, payload: Any) -> str:
            return "[1]"

        def verify(self, payload: Any, text: str) -> bool:
            return same(loads(text), payload)

    assert encode_checked(Lossy(), [1]) == "[1]"
    with pytest.raises(NotApplicableError, match="different data"):
        encode_checked(Lossy(), [2])


def _nested(depth: int) -> Any:
    return {"a": _nested(depth - 1)} if depth else 1


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"a":1}', (True, {"a": 1})),
        ("42", (True, 42)),
        ("[2]{id,ok}:\n  1,true\n  2,no", (True, [{"id": 1, "ok": True}, {"id": 2, "ok": "no"}])),
        ("users[1|]{id|name}:\n  1|Ada", (True, {"users": [{"id": 1, "name": "Ada"}]})),
        ("name: Ada", (False, None)),  # valid TOON, but nothing says it is not prose
        ("See item [3]: it failed", (False, None)),
        ("Login failed", (False, None)),
        ("", (False, None)),
        ("[NaN]", (False, None)),
        ("[1e999]", (False, None)),
        ('{"a":1,"a":2}', (False, None)),
        ("[" * 101 + "]" * 101, (False, None)),
        ('{"a":1}\n{"a":2}\n', (True, [{"a": 1}, {"a": 2}])),
        ('{\n "a": 1\n}\r\n\r\n{\n "a": 2\n}', (True, [{"a": 1}, {"a": 2}])),
        ('{"a":1}{"a":2}', (False, None)),
        ('{"a":1} {"a":2}', (False, None)),
        ('{"a":1}\n[2]', (False, None)),
        ("1\n2\n3", (False, None)),
        ('{"a":1}\nDone', (False, None)),
        ('{"a":1}\n{"a":NaN}', (False, None)),
        ('{"a":1}\n' + '{"a":' * 100_000, (False, None)),
        ('{"a":' * 99 + "1" + "}" * 99 + '\n{"b":1}', (True, [_nested(99), {"b": 1}])),
        ('{"a":' * 100 + "1" + "}" * 100 + '\n{"b":1}', (False, None)),
        ("[" * 100_000, (False, None)),
    ],
    ids=lambda value: repr(value)[:40],
)  # fmt: skip
def test_parse_output(text: str, expected: tuple[bool, Any]) -> None:
    assert parse_output(text) == expected


def test_find_records() -> None:
    rows = [{"id": 1}]
    assert find_records(rows) == (None, rows)
    assert find_records({"total": 9, "items": rows}) == ("items", rows)
    assert find_records({"a": rows, "b": rows}) is None
    assert find_records({"items": []}) is None


def test_plugins_are_loaded_and_name_clashes_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    class EntryPoint:
        def __init__(self, name: str, value: object) -> None:
            self.name = name
            self._value = value

        def load(self) -> object:
            if isinstance(self._value, Exception):
                raise self._value
            return self._value

    class Repr:
        name = "repr"
        note = "example"

        def encode(self, payload: Any) -> str:
            return repr(payload)

        def verify(self, payload: Any, text: str) -> bool:
            return True

    def install(*points: EntryPoint) -> None:
        monkeypatch.setattr(formats_module, "entry_points", lambda group: points)

    install(EntryPoint("repr", Repr))
    assert load_formats()["repr"].encode([1]) == "[1]"

    Repr.name = "json"
    with pytest.raises(FormatError, match="reserved name 'json'"):
        load_formats()

    install(EntryPoint("broken", ImportError("no module")))
    with pytest.raises(FormatError, match="cannot load format 'broken': no module"):
        load_formats()


def test_dumps_refuses_values_json_cannot_hold() -> None:
    with pytest.raises(ValueError, match="Out of range"):
        dumps(float("inf"))
