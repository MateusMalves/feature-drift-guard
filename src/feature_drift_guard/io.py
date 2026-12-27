"""Streaming readers for CSV and JSON Lines datasets.

Rows are yielded one at a time as ``dict[str, str | None]``; ``None`` is the
single missing-value representation downstream, whatever the source used
(empty cell, ``NA``, JSON ``null``...). Nothing is loaded wholesale, so the
same code path works for a 200-row fixture and a 2M-row extract.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Iterator
from pathlib import Path

MISSING_TOKENS = {"", "na", "n/a", "null", "none", "nan", "nil", "-"}


class InputError(ValueError):
    """Bad input file: reported as exit code 2, never as a drift verdict."""


def _normalise(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return None if text.lower() in MISSING_TOKENS else text


def read_rows(path: str | Path) -> Iterator[dict[str, str | None]]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        yield from _read_csv(path)
    elif suffix in {".jsonl", ".ndjson"}:
        yield from _read_jsonl(path)
    else:
        raise InputError(f"unsupported file type {suffix!r} for {path}; use .csv or .jsonl")


def _read_csv(path: Path) -> Iterator[dict[str, str | None]]:
    try:
        handle = path.open(newline="", encoding="utf-8-sig")
    except OSError as exc:
        raise InputError(f"cannot open {path}: {exc}") from exc
    with handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise InputError(f"{path} has no header row")
        duplicates = [n for n in reader.fieldnames if reader.fieldnames.count(n) > 1]
        if duplicates:
            raise InputError(f"{path} has duplicate columns: {sorted(set(duplicates))}")
        for line, row in enumerate(reader, start=2):
            if None in row:  # more cells than the header declares
                raise InputError(f"{path}:{line} has more cells than the header")
            yield {name: _normalise(row.get(name)) for name in reader.fieldnames}


def _read_jsonl(path: Path) -> Iterator[dict[str, str | None]]:
    try:
        handle = path.open(encoding="utf-8")
    except OSError as exc:
        raise InputError(f"cannot open {path}: {exc}") from exc
    with handle:
        for line, raw in enumerate(handle, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                record = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise InputError(f"{path}:{line} is not valid JSON: {exc.msg}") from exc
            if not isinstance(record, dict):
                raise InputError(f"{path}:{line} is not a JSON object")
            yield {str(k): _normalise(v) for k, v in record.items()}


def parse_number(text: str | None) -> float | None:
    """Float value, or ``None`` when missing/unparseable/non-finite."""
    if text is None:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    if value != value or value in (float("inf"), float("-inf")):
        return None
    return value


def row_fingerprint(row: dict[str, str | None], columns: list[str]) -> str:
    """Stable hash of a row over ``columns`` (for duplicate detection)."""
    payload = "\x1f".join("" if row.get(c) is None else str(row[c]) for c in columns)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
