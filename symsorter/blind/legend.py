"""96×96 class tiles for the dot reviewer, taken from the golden library.

Each thumb is pasted onto a fresh RGB image so EXIF, ICC and XMP are dropped.
``other_animal`` and ``unsure`` have no golden class. An item whose survey id
ends in a flight being sliced is skipped, and the next manifest item is used.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from symsorter.blind.dots import DOT_CLASSES

_THUMB = 96
_VERSION = re.compile(r"v\d+")

# Dot class -> (golden class directory, item label). None label means the first item.
_SOURCE: dict[str, tuple[str, str | None]] = {
    "turtle_surface": ("turtle", "turtle_surface"),
    "turtle_deep": ("turtle", "turtle_deep"),
    "dugong": ("dugong", None),
    "ray": ("ray", None),
    "shark": ("shark", None),
}


@dataclass(frozen=True)
class _Pick:
    version: str
    item_id: str
    thumb: Path


def _versions(cls_dir: Path) -> list[Path]:
    if not cls_dir.is_dir():
        return []
    found = [path for path in cls_dir.iterdir() if path.is_dir() and _VERSION.fullmatch(path.name)]
    return sorted(found, key=lambda path: int(path.name[1:]))


def _flight(survey_id: object) -> str:
    if not isinstance(survey_id, str):
        return ""
    text = survey_id.strip().rstrip("/")
    if not text:
        return ""
    return Path(text).name


def _pick(vdir: Path, label: str | None, exclude: set[str]) -> _Pick | None:
    manifest_path = vdir / "manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = manifest.get("items")
    if not isinstance(items, list):
        return None
    for item in items:
        if not isinstance(item, dict):
            continue
        if label is not None and item.get("label") != label:
            continue
        flight = _flight(item.get("survey_id"))
        if flight and flight in exclude:
            continue
        thumb_rel = item.get("thumb")
        if not isinstance(thumb_rel, str) or not thumb_rel:
            continue
        thumb = vdir / "thumbs" / Path(thumb_rel).name
        if not thumb.is_file():
            continue
        return _Pick(vdir.name, str(item.get("id", "")), thumb)
    return None


def legend_sources(golden_root: Path, exclude_surveys: set[str]) -> dict[str, _Pick | None]:
    root = Path(golden_root)
    exclude = set(exclude_surveys)
    chosen: dict[str, _Pick | None] = {}
    for name in DOT_CLASSES:
        spec = _SOURCE.get(name)
        if spec is None:
            chosen[name] = None
            continue
        cls, label = spec
        versions = _versions(root / cls)
        chosen[name] = _pick(versions[-1], label, exclude) if versions else None
    return chosen


def legend_record(golden_root: Path, exclude_surveys: set[str]) -> dict[str, dict | None]:
    """Golden version and item id per dot class, for the encrypted run record."""
    return {
        name: None if pick is None else {"version": pick.version, "id": pick.item_id}
        for name, pick in legend_sources(golden_root, exclude_surveys).items()
    }


def _write_thumb(src: Path, dest: Path) -> None:
    canvas = Image.new("RGB", (_THUMB, _THUMB))
    with Image.open(src) as image:
        fitted = image.convert("RGB").resize((_THUMB, _THUMB), Image.Resampling.LANCZOS)
        canvas.paste(fitted, (0, 0))
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest, format="JPEG", quality=92)


def build_legend(
    golden_root: Path, out_dir: Path, exclude_surveys: set[str]
) -> dict[str, str | None]:
    """Write ``out_dir/<class>.jpg`` where a golden thumb exists.

    Returns every dot class mapped to ``legend/<class>.jpg`` or None.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, str | None] = {}
    for name, pick in legend_sources(golden_root, exclude_surveys).items():
        if pick is None:
            result[name] = None
            continue
        _write_thumb(pick.thumb, out_dir / f"{name}.jpg")
        result[name] = f"legend/{name}.jpg"
    return result
