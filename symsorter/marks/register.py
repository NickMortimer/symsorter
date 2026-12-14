"""Append-only per-survey register file (JSON lines).

Line 1 is a header {"schema", "survey"}; every later line is one row.
Lines are only ever appended; nothing here rewrites or reorders a file.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from symsorter.marks.sealed import Seal, SealedError
from symsorter.marks.schema import FILE_NAME, SCHEMA, validate_row

REQUIRED_KEYS = ("row_id", "entry_id", "image", "shape", "points", "source")


class RegisterError(ValueError):
    """A register file is unreadable or does not match the survey."""


def register_path(survey_dir: Path) -> Path:
    return Path(survey_dir) / FILE_NAME


def read_register(path: Path) -> tuple[dict, list[dict]]:
    """Return (header, rows). A missing or empty file reads as empty."""
    path = Path(path)
    if not path.exists():
        return {"schema": SCHEMA, "survey": None}, []
    _require_file(path)
    try:
        return _parse(path)
    except UnicodeDecodeError:
        raise RegisterError("register is not valid UTF-8") from None


def _require_file(path: Path) -> None:
    if not path.is_file():
        raise RegisterError("register path is not a file")


def _parse(path: Path) -> tuple[dict, list[dict]]:
    header = None
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise RegisterError(f"line {n}: not valid JSON ({e.msg})") from e
            if not isinstance(obj, dict):
                raise RegisterError(f"line {n}: not a JSON object")
            if n == 1:
                if obj.get("schema") != SCHEMA:
                    raise RegisterError(
                        f"line 1: schema {obj.get('schema')!r}, expected {SCHEMA!r}")
                survey = obj.get("survey")
                if not isinstance(survey, str) or not survey:
                    raise RegisterError("line 1: header has no survey name")
                header = obj
                continue
            missing = [k for k in REQUIRED_KEYS if k not in obj]
            if missing:
                raise RegisterError(f"line {n}: missing keys {missing}")
            rows.append(obj)
    if header is None:
        return {"schema": SCHEMA, "survey": None}, []
    return header, rows


def _decision_key(row: dict) -> str:
    src = row["source"]
    return json.dumps(
        [src.get("kind"), src.get("ref"), row["entry_id"], row.get("label"),
         row.get("view"), row.get("source_label"), row["shape"], row["points"]])


def append_rows(path: Path, survey: str, rows: list[dict], *,
                dedup: bool = True) -> int:
    """Append rows; return how many were written.

    With dedup (the default) a row whose decision key is already present is
    skipped; with dedup=False the caller has already decided what is new.
    """
    path = Path(path)
    for r in rows:
        validate_row(r)
    header, existing = read_register(path)
    data = path.read_bytes() if path.exists() else b""
    has_header = bool(data)
    if has_header and not data.endswith(b"\n"):
        last_line = data.count(b"\n") + 1
        raise RegisterError(
            f"line {last_line}: last line has no newline; "
            f"refusing to append to {path}")
    if has_header and header["survey"] != survey:
        raise RegisterError(
            f"{path} belongs to survey {header['survey']!r}, not {survey!r}")
    seen = {_decision_key(r) for r in existing}
    lines = []
    if not has_header:
        lines.append(json.dumps({"schema": SCHEMA, "survey": survey}))
    written = 0
    for r in rows:
        key = _decision_key(r)
        if dedup and key in seen:
            continue
        seen.add(key)
        lines.append(json.dumps(r))
        written += 1
    if written == 0:
        return 0
    with path.open("a", encoding="utf-8") as f:
        f.write("".join(line + "\n" for line in lines))
        f.flush()
        os.fsync(f.fileno())
    return written


def read_open_register(path: Path, flight: str, seal: Seal) -> tuple[dict, list[dict]]:
    """read_register, after checking the header's survey name against the seal.

    Only the first line is read before the checks: a header naming a sealed
    survey, or a survey other than the folder's flight, is refused before any
    data line is parsed.
    """
    path = Path(path)
    if path.exists():
        _require_file(path)
        try:
            with path.open("r", encoding="utf-8") as f:
                first = f.readline()
        except UnicodeDecodeError:
            raise RegisterError("line 1: not valid UTF-8") from None
        survey = None
        if first.strip():
            try:
                obj = json.loads(first)
            except json.JSONDecodeError as e:
                raise RegisterError(f"line 1: not valid JSON ({e.msg})") from e
            if isinstance(obj, dict):
                survey = obj.get("survey")
        if first.strip():
            if not isinstance(survey, str) or not survey:
                raise RegisterError("line 1: header has no survey name")
            try:
                seal.refuse(survey)
            except SealedError:
                # The name came from the file: do not repeat it.
                raise SealedError(
                    "register header names a sealed survey; refused") from None
            if survey.casefold() != flight.casefold():
                raise RegisterError(
                    "register is for a different survey than its folder")
    return read_register(path)
