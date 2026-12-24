"""CSV for flat lists of records."""

from __future__ import annotations

import csv
import io

from payloadbench.errors import NotApplicableError
from payloadbench.payload import Json, dumps, find_records, is_scalar


def _cell(value: Json) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else dumps(value)


def _table(payload: Json) -> list[list[str]]:
    found = find_records(payload)
    if found is None:
        raise NotApplicableError("not a list of records")
    key, records = found
    if key is not None and len(payload) > 1:
        raise NotApplicableError("the object has other keys besides its records")
    columns = list(records[0])
    if not columns:
        raise NotApplicableError("records have no fields")
    for record in records:
        if record.keys() != records[0].keys():
            raise NotApplicableError("records have different fields")
        if not all(is_scalar(value) for value in record.values()):
            raise NotApplicableError("records contain nested values")
    return [columns, *([_cell(record[column]) for column in columns] for record in records)]


class CsvFormat:
    name = "csv"
    note = "loses type information"

    def encode(self, payload: Json) -> str:
        buffer = io.StringIO()
        csv.writer(buffer, lineterminator="\n").writerows(_table(payload))
        return buffer.getvalue()

    def verify(self, payload: Json, text: str) -> bool:
        """Compare cells as text, because CSV has no types to compare."""
        try:
            return list(csv.reader(io.StringIO(text, newline=""))) == _table(payload)
        except csv.Error:  # for example a cell above the reader's size limit
            return False
