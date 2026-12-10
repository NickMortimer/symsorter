"""Permanent reviewer ids. Names stay in the registry and never go out with a set."""
from __future__ import annotations

import json
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_REGISTRY = Path("~/proj/slices/reviewers.jsonl").expanduser()
_ALPHABET = "23456789ABCDEFGHJKMNPQRSTUVWXYZ"
ID_RE = re.compile(r"^R-[2-9A-HJKMNP-Z]{4}$")


def load_registry(path: Path) -> dict[str, str]:
    """Id to current name. A missing file is empty. The last line for an id wins."""
    path = Path(path)
    if not path.is_file():
        return {}
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        data = json.loads(line)
        out[str(data["id"])] = str(data["name"])
    return out


def _append(path: Path, rid: str, name: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "id": rid,
        "name": name,
        "added": datetime.now(timezone.utc).isoformat(),
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def _mint(taken: set[str]) -> str:
    for _ in range(10000):
        body = "".join(secrets.choice(_ALPHABET) for _ in range(4))
        rid = f"R-{body}"
        if rid not in taken:
            return rid
    raise RuntimeError("could not mint a unique reviewer id")


def add_reviewer(path: Path, name: str) -> str:
    """Append a new id for ``name`` and return it. Ids are never reused."""
    path = Path(path)
    taken = set(load_registry(path))
    rid = _mint(taken)
    _append(path, rid, name)
    return rid


def rename_reviewer(path: Path, rid: str, name: str) -> None:
    """Append a new name for an existing id. KeyError if the id is unknown."""
    path = Path(path)
    if rid not in load_registry(path):
        raise KeyError(rid)
    _append(path, rid, name)


def check_ids(path: Path, ids: list[str]) -> None:
    """Raise ValueError naming every id that is not in the registry."""
    known = load_registry(path)
    unknown: list[str] = []
    seen: set[str] = set()
    for rid in ids:
        if rid in known or rid in seen:
            continue
        unknown.append(rid)
        seen.add(rid)
    if unknown:
        raise ValueError("unknown reviewer id: " + ", ".join(unknown))
