"""Reviewer identity for a grid folder, and the UTC time stored on a label."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

# The folder itself plus this many parents. A reviewer tree is
# reviewer-<id>-<uuid8>/<pass>/images, so review.json is two levels up.
_MAX_PARENTS = 3


def utc_now_z() -> str:
    """ISO 8601 UTC with seconds precision and a trailing Z."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_reviewer(folder: Path) -> tuple[str | None, str | None]:
    """``(reviewer_id, reviewer_name)`` for ``folder``.

    The nearest ``review.json`` in ``folder`` or its parents, up to three
    levels, wins (keys ``reviewer_id`` and ``reviewer_name``). Otherwise the
    ``reviewer/id`` and ``reviewer/name`` values in
    ``QSettings("SymSorter", "SymSorter")``. Missing identity is ``(None, None)``.
    """
    current = Path(folder)
    for _ in range(_MAX_PARENTS + 1):
        found = _identity_from_review_json(current / "review.json")
        if found is not None:
            return found
        parent = current.parent
        if parent == current:
            break
        current = parent
    return _identity_from_settings()


def _identity_from_review_json(path: Path) -> tuple[str | None, str | None] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    if "reviewer_id" not in data and "reviewer_name" not in data:
        return None
    return _clean(data.get("reviewer_id")), _clean(data.get("reviewer_name"))


def _identity_from_settings() -> tuple[str | None, str | None]:
    # Imported here so this module loads without a QApplication, and so tests
    # can replace QSettings before the read.
    from PySide6.QtCore import QSettings

    store = QSettings("SymSorter", "SymSorter")
    return _clean(store.value("reviewer/id")), _clean(store.value("reviewer/name"))


def _clean(value) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None
