"""Oceane's labelme marks on a frame."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List

# Turtle classes, in the order the dot key uses for the two turtle slots.
TURTLE_LABELS = ("turtle_deep", "turtle_surface")


@dataclass(frozen=True)
class Mark:
    frame: str
    label: str
    u: float
    v: float
    mark_id: str


def read_labelme(path: Path) -> List[Mark]:
    """Point shapes, and circle shapes (centre is the first point).

    Other shape types are ignored. mark_id is '{stem}#{shape_index}' with the
    index in the file's shapes list, so a skipped shape keeps its number.
    A missing file is an empty list.
    """
    path = Path(path)
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    stem = path.stem
    marks: List[Mark] = []
    for index, shape in enumerate(data.get("shapes") or []):
        if shape.get("shape_type") not in ("point", "circle"):
            continue
        points = shape.get("points") or []
        if not points:
            continue
        u, v = points[0]
        marks.append(Mark(
            stem, str(shape.get("label") or ""), float(u), float(v),
            f"{stem}#{index}",
        ))
    return marks
