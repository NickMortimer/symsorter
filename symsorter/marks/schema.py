"""Row schema and shape geometry for the per-survey marks register.

All positions are original picture pixels. No geographic coordinates are stored.
"""
from __future__ import annotations

import hashlib
import math
import uuid

SCHEMA = "symsorter.marks_register/1"
FILE_NAME = "marks_register.jsonl"

CERTAINTY_RANK = {"settled": 3, "checked": 2, "unsure": 2, "original": 1}
VIEWS = ("surface", "just_below", "deep")
SHAPE_RANK = {"polygon": 3, "box": 2, "point": 1}


class RowError(ValueError):
    """A register row is malformed."""


def _normalise_points(shape, points):
    pts = [[p[0], p[1]] for p in points]
    if shape == "box" and len(pts) == 2:
        (xa, ya), (xb, yb) = pts
        pts = [[min(xa, xb), min(ya, yb)], [max(xa, xb), max(ya, yb)]]
    return pts


def bbox_of(shape, points):
    """[x1, y1, x2, y2] enclosing the shape, or None for a point."""
    if shape == "point" or not points:
        return None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return [min(xs), min(ys), max(xs), max(ys)]


def area_of(shape, points):
    """Area in pixels: box width*height, polygon shoelace, None for a point."""
    if shape == "point" or not points:
        return None
    if shape == "box":
        (x1, y1), (x2, y2) = points[0], points[1]
        return abs(x2 - x1) * abs(y2 - y1)
    total = 0.0
    n = len(points)
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2


def make_row(*, survey, image, shape, points, label, certainty, by,
             source_kind, source_ref, time, time_is_import=False, view=None,
             false_positive=False, detector=None, group_id=None, note="",
             entry_id=None, retracted=False, source_label=None):
    """Build a row dict. Does not validate; see validate_row."""
    pts = _normalise_points(shape, points)
    bbox = bbox_of(shape, pts)
    if entry_id is None:
        key = f"{survey}|{image}|{source_kind}|{source_ref}"
        entry_id = "e-" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
    row = {
        "row_id": uuid.uuid4().hex,
        "entry_id": entry_id,
        "image": image,
        "shape": shape,
        "points": pts,
        "bbox": bbox,
        "area_px": area_of(shape, pts),
        "bbox_area_px": None if bbox is None
        else (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]),
        "label": label,
        "source_label": source_label,
        "view": view,
        "false_positive": false_positive,
        "certainty": certainty,
        "by": by,
        "time": time,
        "source": {"kind": source_kind, "ref": source_ref},
        "detector": detector,
        "group_id": group_id,
        "note": note,
        "retracted": retracted,
    }
    if time_is_import:
        row["time_is_import"] = True
    return row


def validate_row(row, frame_wh=None):
    """Raise RowError if the row breaks a schema rule."""
    shape = row.get("shape")
    if shape not in SHAPE_RANK:
        raise RowError(f"unknown shape {shape!r}")
    if row.get("certainty") not in CERTAINTY_RANK:
        raise RowError(f"unknown certainty {row.get('certainty')!r}")
    sl = row.get("source_label")
    if sl is not None and (not isinstance(sl, str) or not sl):
        raise RowError("source_label must be None or a non-empty string")
    if row.get("view") is not None and row.get("view") not in VIEWS:
        raise RowError(f"unknown view {row.get('view')!r}")
    if row.get("view") is not None and row.get("label") != "turtle":
        raise RowError("view is only allowed when label is 'turtle'")

    pts = row.get("points")
    if not isinstance(pts, (list, tuple)):
        raise RowError("points must be a list")
    need = {"point": 1, "box": 2}.get(shape)
    if need is not None and len(pts) != need:
        raise RowError(f"{shape} needs {need} point(s), got {len(pts)}")
    if shape == "polygon" and len(pts) < 3:
        raise RowError(f"polygon needs at least 3 points, got {len(pts)}")
    for p in pts:
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise RowError(f"bad point {p!r}")
        for v in p:
            if isinstance(v, bool) or not isinstance(v, (int, float)) \
                    or not math.isfinite(v):
                raise RowError(f"non-finite or non-numeric coordinate {v!r}")
    if shape == "box":
        (x1, y1), (x2, y2) = pts
        if not (x1 < x2 and y1 < y2):
            raise RowError("box must have x1 < x2 and y1 < y2")
    if frame_wh is not None:
        w, h = frame_wh
        for x, y in pts:
            if not (0 <= x <= w and 0 <= y <= h):
                raise RowError(f"point ({x}, {y}) outside the {w}x{h} picture")
