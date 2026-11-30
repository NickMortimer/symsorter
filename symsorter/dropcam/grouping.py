"""Group drop-camera frames into bursts (regex group number) and stations (split at clipboard)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

DEFAULT_GROUP_REGEX = r"_(\d{4})_D_\d+\.JPG$"
_STAMP = re.compile(r"\d{14}")


def _compile(pattern: str) -> re.Pattern:
    return re.compile(pattern, re.IGNORECASE)


def validate_group_regex(pattern: str) -> str | None:
    """Return an error message, or None if the pattern is usable."""
    try:
        rx = _compile(pattern)
    except re.error as e:
        return f"Not a valid regex: {e}"
    if rx.groups != 1:
        return f"The regex needs exactly one capture group (it has {rx.groups})."
    return None


def read_frame_classes(json_path: Path) -> tuple[list[str], dict[str, str]]:
    """(category names, filename -> class name) from a SymSorter classifications.json."""
    coco = json.loads(Path(json_path).read_text(encoding="utf-8"))
    cats = coco.get("categories", [])
    names = [str(c["name"]) for c in cats]
    by_id = {c["id"]: str(c["name"]) for c in cats}
    files = {img["id"]: img["file_name"] for img in coco.get("images", [])}
    classes: dict[str, str] = {}
    for ann in coco.get("annotations", []):
        fn = files.get(ann.get("image_id"))
        name = by_id.get(ann.get("category_id"), ann.get("category_name"))
        if fn is not None and name is not None:
            classes[fn] = str(name)
    return names, classes


@dataclass(frozen=True)
class Group:
    key: str
    stamp: str
    files: tuple[str, ...]


@dataclass(frozen=True)
class Station:
    index: int
    key: str
    clipboard_files: tuple[str, ...]
    groups: tuple[Group, ...]
    pickable: tuple[str, ...]


def _stamp(name: str) -> str:
    m = _STAMP.search(name)
    return m.group(0) if m else ""


def group_frames(filenames: Iterable[str], pattern: str) -> tuple[list[Group], list[str]]:
    """Ordered groups (runs of consecutive same-key files in time order) and ignored names."""
    rx = _compile(pattern)
    matched, ignored = [], []
    for name in filenames:
        m = rx.search(name)
        if m is None:
            ignored.append(name)
        else:
            key = m.group(1)
            num = (0, int(key), "") if key.isdigit() else (1, 0, key)
            matched.append(((_stamp(name), num, name), key, name))
    matched.sort(key=lambda t: t[0])
    groups: list[Group] = []
    run: list[str] = []
    run_key = None
    for _, key, name in matched:
        if run and key != run_key:
            groups.append(Group(run_key, _stamp(run[0]), tuple(sorted(run))))
            run = []
        run_key = key
        run.append(name)
    if run:
        groups.append(Group(run_key, _stamp(run[0]), tuple(sorted(run))))
    return groups, sorted(ignored)


def build_stations(groups: list[Group], classes: dict[str, str], clipboard_class: str,
                   pickable_classes: set[str]) -> list[Station]:
    """Split groups into stations; a new station starts at each clipboard group."""
    def is_clip(g: Group) -> bool:
        return sum(classes.get(f) == clipboard_class for f in g.files) * 2 > len(g.files)

    raw: list[tuple[str, list[str], list[Group]]] = []  # key, clipboard files, groups
    prev_clip = False
    for g in groups:
        if is_clip(g):
            if prev_clip and raw:
                raw[-1][1].extend(g.files)
            else:
                raw.append((g.key, list(g.files), []))
            prev_clip = True
        else:
            if not raw:
                raw.append(("none", [], []))
            raw[-1][2].append(g)
            prev_clip = False

    seen: dict[str, int] = {}
    stations = []
    for i, (key, clip, gs) in enumerate(raw, start=1):
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > 1:
            key = f"{key}-{seen[key]}"
        pick = tuple(f for g in gs for f in g.files if classes.get(f) in pickable_classes)
        stations.append(Station(i, key, tuple(clip), tuple(gs), pick))
    return stations
