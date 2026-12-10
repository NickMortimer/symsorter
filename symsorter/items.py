"""Sidecar record for one folder of thumbs the grid can open.

``items.json`` (schema ``symsorter.items/1``) sits beside the images and the
grid npz. Every field except ``file`` is optional, so a plain image folder
still loads. Null fields are omitted. ``score_kind`` is top-level on the
document, not on each item.

``box`` is ``[x1, y1, x2, y2]`` in source-frame pixels, the same rectangle
``candidates.json`` stores. Exported file names replace ``#`` with ``~``;
``id`` keeps the real id.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from symsorter.review.contract import ContractError

ITEMS_SCHEMA = "symsorter.items/1"
_NAME = "items.json"


@dataclass(frozen=True)
class Item:
    """One thumb in ``items.json``.

    ``box`` is ``[x1, y1, x2, y2]`` in source-frame pixels (as in
    ``candidates.json``). Null fields are omitted. ``score_kind`` is
    top-level on the document. Exported file names replace ``#`` with ``~``
    while ``id`` keeps the real id.
    """

    file: str
    id: str | None = None
    survey: str | None = None
    flight: str | None = None
    frame_stem: str | None = None
    box: tuple[float, float, float, float] | None = None
    score: float | None = None
    probs: dict[str, float] | None = None
    group: str | None = None


def load_items(folder: Path) -> tuple[dict[str, Item], str | None, str]:
    """``(by file, encoder, score_kind)``. A missing file is an empty detector set."""
    path = Path(folder) / _NAME
    if not path.exists():
        return {}, None, "detector"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ContractError(f"{path}: invalid JSON ({exc})") from exc
    if not isinstance(data, dict):
        raise ContractError(f"{path}: top level must be an object")
    if data.get("schema") != ITEMS_SCHEMA:
        raise ContractError(
            f"{path}: unknown schema {data.get('schema')!r}, expected {ITEMS_SCHEMA!r}"
        )
    encoder = data.get("encoder")
    if encoder is not None and not isinstance(encoder, str):
        raise ContractError(f"{path}: encoder must be a string or null")
    if "score_kind" in data:
        score_kind = data["score_kind"]
        if not isinstance(score_kind, str):
            raise ContractError(f"{path}: score_kind must be a string")
    else:
        score_kind = "detector"
    raw_items = data.get("items")
    if not isinstance(raw_items, list):
        raise ContractError(f"{path}: items must be a list")
    by_file = {}
    for index, raw in enumerate(raw_items):
        item = _item_from(path, index, raw)
        if item.file in by_file:
            raise ContractError(f"{path}: duplicate file {item.file!r}")
        by_file[item.file] = item
    return by_file, encoder, score_kind


def write_items(
    folder: Path,
    items: list[Item],
    encoder: str | None,
    score_kind: str = "detector",
) -> None:
    folder = Path(folder)
    files = [item.file for item in items]
    if len(files) != len(set(files)):
        raise ContractError("duplicate item file names")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / _NAME
    payload = {
        "schema": ITEMS_SCHEMA,
        "encoder": encoder,
        "score_kind": score_kind,
        "items": [_item_dict(item) for item in items],
    }
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _item_dict(item: Item) -> dict:
    data: dict[str, Any] = {"file": item.file}
    for key in ("id", "survey", "flight", "frame_stem", "score", "group"):
        value = getattr(item, key)
        if value is not None:
            data[key] = value
    if item.box is not None:
        data["box"] = [float(v) for v in item.box]
    if item.probs is not None:
        data["probs"] = {str(k): float(v) for k, v in item.probs.items()}
    return data


def _item_from(path: Path, index: int, raw: Any) -> Item:
    if not isinstance(raw, dict):
        raise ContractError(f"{path}: item {index} must be an object")
    file = raw.get("file")
    if not isinstance(file, str) or file == "":
        raise ContractError(f"{path}: item {index} missing file")
    return Item(
        file=file,
        id=_opt_str(raw, "id", path),
        survey=_opt_str(raw, "survey", path),
        flight=_opt_str(raw, "flight", path),
        frame_stem=_opt_str(raw, "frame_stem", path),
        box=_opt_box(raw, path),
        score=_opt_float(raw, "score", path),
        probs=_opt_probs(raw, path),
        group=_opt_str(raw, "group", path),
    )


def _opt_str(raw: dict, key: str, path: Path) -> str | None:
    if key not in raw or raw[key] is None:
        return None
    if not isinstance(raw[key], str):
        raise ContractError(f"{path}: {key} must be a string or null")
    return raw[key]


def _opt_float(raw: dict, key: str, path: Path) -> float | None:
    if key not in raw or raw[key] is None:
        return None
    try:
        return float(raw[key])
    except (TypeError, ValueError) as exc:
        raise ContractError(f"{path}: {key} must be a number or null") from exc


def _opt_box(raw: dict, path: Path):
    if "box" not in raw or raw["box"] is None:
        return None
    box = raw["box"]
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ContractError(f"{path}: box must be four numbers")
    try:
        return tuple(float(v) for v in box)
    except (TypeError, ValueError) as exc:
        raise ContractError(f"{path}: box must be four numbers") from exc


def _opt_probs(raw: dict, path: Path):
    if "probs" not in raw or raw["probs"] is None:
        return None
    probs = raw["probs"]
    if not isinstance(probs, dict):
        raise ContractError(f"{path}: probs must be an object or null")
    try:
        return {str(k): float(v) for k, v in probs.items()}
    except (TypeError, ValueError) as exc:
        raise ContractError(f"{path}: probs values must be numbers") from exc
