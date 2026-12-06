"""Dot project and dot review file contract.

A reviewer folder holds project.json. review.jsonl is one JSON object per line;
the last row for a slice wins. Coordinates are slice pixels.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

PROJECT_SCHEMA = "symsorter.dot_project/2"
REVIEW_SCHEMA = "symsorter.dot_review/2"
DOT_CLASSES = (
    "turtle_surface",
    "turtle_deep",
    "dugong",
    "ray",
    "shark",
    "other_animal",
    "unsure",
)
KEYS = {
    "1": "turtle_surface",
    "2": "turtle_deep",
    "3": "dugong",
    "4": "ray",
    "5": "shark",
    "6": "other_animal",
    "U": "unsure",
}
_HIT_PX = 12.0


@dataclass(frozen=True)
class Dot:
    x: float
    y: float
    cls: str


@dataclass(frozen=True)
class DotProject:
    set_uuid: str
    review_uuid: str
    reviewer_id: str
    slices: tuple[str, ...]
    slice_px: int = 624
    margin_px: int = 64
    classes: tuple[str, ...] = DOT_CLASSES
    legend: dict[str, str | None] | None = None

    def __post_init__(self) -> None:
        raw = self.legend if isinstance(self.legend, dict) else {}
        full: dict[str, str | None] = {}
        for name in self.classes:
            value = raw.get(name)
            full[name] = value if isinstance(value, str) and value else None
        object.__setattr__(self, "legend", full)


@dataclass(frozen=True)
class DotRow:
    slice: str
    set_uuid: str
    review_uuid: str
    reviewer_id: str
    time: str
    dots: tuple[Dot, ...]
    seconds: float
    tiles_seen: int | None = None


def save_project(directory: Path, project: DotProject) -> None:
    payload = {
        "schema": PROJECT_SCHEMA,
        "set_uuid": project.set_uuid,
        "review_uuid": project.review_uuid,
        "reviewer_id": project.reviewer_id,
        "slices": [
            {"slice": sid, "image": f"images/{sid}.jpg"} for sid in project.slices
        ],
        "slice_px": project.slice_px,
        "margin_px": project.margin_px,
        "classes": list(project.classes),
        "legend": {name: (project.legend or {}).get(name) for name in project.classes},
    }
    path = Path(directory) / "project.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_project(directory: Path) -> DotProject:
    path = Path(directory) / "project.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{path}: invalid JSON ({e})") from e
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be an object")
    if data.get("schema") != PROJECT_SCHEMA:
        raise ValueError(
            f"{path}: unknown schema {data.get('schema')!r}, "
            f"expected {PROJECT_SCHEMA!r}"
        )
    try:
        slices: list[str] = []
        images: list[str] = []
        for entry in data["slices"]:
            if not isinstance(entry, dict) or not entry.get("image"):
                raise ValueError(f"{path}: missing image")
            slices.append(entry["slice"])
            images.append(entry["image"])
        project = DotProject(
            set_uuid=data["set_uuid"],
            review_uuid=data["review_uuid"],
            reviewer_id=data["reviewer_id"],
            slices=tuple(slices),
            slice_px=int(data["slice_px"]),
            margin_px=int(data["margin_px"]),
            classes=tuple(data["classes"]),
            legend=_read_legend(data, tuple(data["classes"]), path, directory),
        )
    except ValueError:
        raise
    except (KeyError, TypeError) as e:
        raise ValueError(f"{path}: malformed project ({e})") from e
    absent = [im for im in images if not (Path(directory) / im).is_file()]
    if absent:
        raise ValueError(f"{path}: missing image {absent[0]} ({len(absent)} absent)")
    return project


def _read_legend(data: dict, classes: tuple[str, ...], path: Path, directory: Path) -> dict[str, str | None]:
    """Missing ``legend`` is all null so an older project still opens."""
    if "legend" not in data or data["legend"] is None:
        return {name: None for name in classes}
    raw = data["legend"]
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: legend must be an object")
    out: dict[str, str | None] = {}
    for name in classes:
        value = raw.get(name)
        if value is None:
            out[name] = None
            continue
        if not isinstance(value, str) or not value:
            raise ValueError(f"{path}: bad legend entry for {name}")
        if not (Path(directory) / value).is_file():
            raise ValueError(f"{path}: missing legend {value}")
        out[name] = value
    return out


def _row_dict(row: DotRow) -> dict:
    payload = {
        "schema": REVIEW_SCHEMA,
        "slice": row.slice,
        "set_uuid": row.set_uuid,
        "review_uuid": row.review_uuid,
        "reviewer_id": row.reviewer_id,
        "time": row.time,
        "dots": [
            {"x": float(dot.x), "y": float(dot.y), "class": dot.cls} for dot in row.dots
        ],
        "seconds": float(row.seconds),
    }
    if row.tiles_seen is not None:
        payload["tiles_seen"] = int(row.tiles_seen)
    return payload


def _dot_from(entry: object, where: str) -> Dot:
    if not isinstance(entry, dict):
        raise ValueError(f"{where}: dot must be an object")
    cls = entry.get("class")
    if cls not in DOT_CLASSES:
        raise ValueError(f"{where}: bad class {cls!r}")
    try:
        return Dot(float(entry["x"]), float(entry["y"]), cls)
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"{where}: bad dot ({e})") from e


def _row_from(data: object, where: str) -> DotRow:
    if not isinstance(data, dict):
        raise ValueError(f"{where}: row must be an object")
    if data.get("schema") != REVIEW_SCHEMA:
        raise ValueError(
            f"{where}: unknown schema {data.get('schema')!r}, "
            f"expected {REVIEW_SCHEMA!r}"
        )
    try:
        dots = tuple(_dot_from(dot, where) for dot in data["dots"])
        seen = data.get("tiles_seen")
        return DotRow(
            slice=data["slice"],
            set_uuid=data["set_uuid"],
            review_uuid=data["review_uuid"],
            reviewer_id=data["reviewer_id"],
            time=data["time"],
            dots=dots,
            seconds=float(data["seconds"]),
            tiles_seen=None if seen is None else int(seen),
        )
    except ValueError:
        raise
    except (KeyError, TypeError) as e:
        raise ValueError(f"{where}: malformed row ({e})") from e


def append_row(path: Path, row: DotRow) -> None:
    path = Path(path)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(_row_dict(row)) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def load_rows(path: Path) -> dict[str, DotRow]:
    """Last row per slice wins. A missing file is an empty review."""
    path = Path(path)
    if not path.exists():
        return {}
    out: dict[str, DotRow] = {}
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        where = f"{path}:{lineno}"
        try:
            data = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"{where}: invalid JSON ({e})") from e
        row = _row_from(data, where)
        out[row.slice] = row
    return out


def first_not_done(project: DotProject, rows: dict[str, DotRow]) -> int | None:
    for index, slice_id in enumerate(project.slices):
        if slice_id not in rows:
            return index
    return None


class DotState:
    """Dots on one slice. Click removes the nearest dot within 12 px, else adds one."""

    def __init__(self, slice: str):
        self.slice = slice
        self.cls = "turtle_surface"
        self._dots: list[Dot] = []
        self._undo: list[list[Dot]] = []

    @classmethod
    def from_row(cls, row: DotRow) -> DotState:
        state = cls(row.slice)
        state._dots = list(row.dots)
        return state

    @property
    def dots(self) -> tuple[Dot, ...]:
        return tuple(self._dots)

    def set_class(self, key: str) -> None:
        if key in KEYS:
            self.cls = KEYS[key]

    def click(self, x: float, y: float) -> None:
        self._undo.append(list(self._dots))
        nearest = _nearest_within(self._dots, x, y, _HIT_PX)
        if nearest is None:
            self._dots.append(Dot(float(x), float(y), self.cls))
        else:
            del self._dots[nearest]

    def undo(self) -> None:
        if self._undo:
            self._dots = self._undo.pop()

    def row(self, set_uuid: str, review_uuid: str, reviewer_id: str, seconds: float,
            tiles_seen: int | None = None) -> DotRow:
        return DotRow(
            slice=self.slice,
            set_uuid=set_uuid,
            review_uuid=review_uuid,
            reviewer_id=reviewer_id,
            time=datetime.now().astimezone().isoformat(timespec="seconds"),
            dots=self.dots,
            seconds=float(seconds),
            tiles_seen=None if tiles_seen is None else int(tiles_seen),
        )


def _nearest_within(dots: list[Dot], x: float, y: float, radius: float) -> int | None:
    best_i: int | None = None
    best_d = radius * radius
    for i, dot in enumerate(dots):
        dist = (dot.x - x) ** 2 + (dot.y - y) ** 2
        if dist <= best_d and (best_i is None or dist < best_d):
            best_i = i
            best_d = dist
    return best_i
