"""Append-only grid edits for one flight, and the labels they resolve to.

``decisions.jsonl`` stays the review engine's record. This module only reads it.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from symsorter.review.contract import load_decisions

AUDIT_SCHEMA = "symsorter.audit/1"
_NAME = "audit.jsonl"


@dataclass(frozen=True)
class AuditRow:
    """One grid edit. ``time`` is ``utc_now_z()``: UTC, whole seconds, trailing Z."""

    id: str
    label: str | None
    reviewer: str
    time: str
    how: str = "grid"

    def to_dict(self) -> dict:
        return {
            "schema": AUDIT_SCHEMA,
            "id": self.id,
            "label": self.label,
            "reviewer": self.reviewer,
            "time": self.time,
            "how": self.how,
        }

    @staticmethod
    def from_dict(data: dict) -> "AuditRow":
        if not isinstance(data, dict):
            raise ValueError("audit row must be a JSON object")
        # Absent schema is v1. A different value is refused so a later reader
        # can tell the lines apart; load_audit reports that and skips the line.
        if "schema" in data and data["schema"] != AUDIT_SCHEMA:
            raise ValueError(
                f"unknown schema {data['schema']!r}, expected {AUDIT_SCHEMA!r}"
            )
        required = ("id", "label", "reviewer", "time")
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError("audit row missing " + ", ".join(missing))
        label = data["label"]
        if label is not None and not isinstance(label, str):
            raise ValueError("label must be a string or null")
        how = data.get("how", "grid")
        if not isinstance(how, str):
            raise ValueError("how must be a string")
        for key in ("id", "reviewer", "time"):
            if not isinstance(data[key], str):
                raise ValueError(f"{key} must be a string")
        return AuditRow(
            data["id"], label, data["reviewer"], data["time"], how
        )


def append_audit(flight_dir: Path, row: AuditRow) -> None:
    """One JSON line on ``<flight>/audit.jsonl``. A torn tail stays on its own line."""
    path = Path(flight_dir) / _NAME
    line = json.dumps(row.to_dict()) + "\n"
    prefix = ""
    if path.is_file() and path.stat().st_size > 0:
        with open(path, "rb") as handle:
            handle.seek(-1, os.SEEK_END)
            if handle.read(1) != b"\n":
                prefix = "\n"
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(prefix + line)
        handle.flush()
        os.fsync(handle.fileno())


def load_audit(flight_dir: Path) -> tuple[list[AuditRow], list[str]]:
    """Rows and problem descriptions. A bad line is skipped and never raised."""
    path = Path(flight_dir) / _NAME
    if not path.exists():
        return [], []
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        return [], [f"{path}: {exc}"]
    rows: list[AuditRow] = []
    problems: list[str] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            problems.append(f"{path}:{lineno}: invalid JSON ({exc.msg})")
            continue
        try:
            rows.append(AuditRow.from_dict(data))
        except (TypeError, ValueError) as exc:
            problems.append(f"{path}:{lineno}: {exc}")
    return rows, problems


_UNSURE = "unsure"
_REJECT = "reject"
_REJECT_FATES = frozenset({"reject", "rejected"})


def _fate_label(fate: str) -> str | None:
    """A carried fate as a grid label. ``unsure`` is not a label."""
    if fate == _UNSURE:
        return None
    if fate in _REJECT_FATES:
        return _REJECT
    return fate


def _screen_labels(row) -> dict[str, str]:
    """Labels one committed screen contributes. Unsure ids are absent.

    Stamped ``labels`` keep their class name. ``carried`` is the fate of the
    other looks of a sighting (``unsure`` stays out; ``rejected`` is
    ``reject``). ``single_rejects`` are ``reject``. A shown id that is not
    stamped and not unsure is ``reject``.
    """
    marked: dict[str, str] = {}
    for sid, name in row.labels.items():
        marked[sid] = name
    for sid, fate in row.carried.items():
        label = _fate_label(fate)
        if label is None:
            marked.pop(sid, None)
        else:
            marked[sid] = label
    for sid in row.single_rejects:
        marked[sid] = _REJECT
    unsure = set(row.unsure)
    stamped = set(row.labels)
    for sid in row.shown:
        if sid not in stamped and sid not in unsure:
            marked[sid] = _REJECT
    for sid in unsure:
        marked.pop(sid, None)
    return marked


def _decision_labels(flight_dir: Path) -> dict[str, str | None]:
    """Labels implied by committed screens, after undo.

    An undo names a screen number. That screen no longer counts. A later
    commit of the same number counts again.

    For each screen that still counts, in order:
    - ``labels``: the stamped class name
    - ``carried``: other looks of a sighting take that fate. ``unsure`` is
      not a label. ``rejected`` and ``reject`` are the label ``reject``
    - ``single_rejects``: the label ``reject``
    - a shown id that is not stamped and not in ``unsure``: the label ``reject``
    - an id in ``unsure`` stays unlabelled
    """
    stack: list[tuple[int, dict]] = []
    for row in load_decisions(Path(flight_dir) / "decisions.jsonl"):
        if row.undo is not None:
            for index in range(len(stack) - 1, -1, -1):
                if stack[index][0] == row.undo:
                    del stack[index]
                    break
            continue
        stack.append((row.screen, _screen_labels(row)))
    labels: dict[str, str | None] = {}
    for _screen, marked in stack:
        labels.update(marked)
    return labels


def current_labels(flight_dir: Path) -> dict[str, str | None]:
    """Each id's label: the decision-log replay, then the latest audit row.

    The decision log contributes, after undo, stamped ``labels``, ``carried``
    fates of the other looks (``unsure`` stays unlabelled; ``rejected`` is
    ``reject``), ``single_rejects`` as ``reject``, and shown ids that are not
    stamped and not unsure as ``reject``. An audit row replaces that label;
    ``None`` clears it. An id in neither file is absent.
    """
    flight_dir = Path(flight_dir)
    labels = _decision_labels(flight_dir)
    rows, _problems = load_audit(flight_dir)
    for row in rows:
        labels[row.id] = row.label
    return labels
