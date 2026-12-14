"""Row schema and shape geometry for the per-survey marks register.

A mark's pixel position in the original picture is its primary record. A
position row (source kind "position", written only by marks-locate) may also
carry a provisional ground position computed from the photo's pose; it is
derived, never a judgment.
"""
from __future__ import annotations

import hashlib
import math
import uuid
from datetime import datetime, timezone

from symsorter.marks.labels import LABELS

SCHEMA = "symsorter.marks_register/1"
FILE_NAME = "marks_register.jsonl"

CERTAINTY_RANK = {"settled": 3, "checked": 2, "unsure": 2, "original": 1}
VIEWS = ("surface", "just_below", "deep")
SHAPE_RANK = {"polygon": 3, "box": 2, "point": 1}
POSITION_KIND = "position"
POSITION_KEYS = ("easting", "northing", "crs", "pose_version", "method")
# A position withdrawn because the photo's pose was retired or cannot project.
WITHDRAWN_KEYS = ("withdrawn", "pose_version")


REQUIRED_ROW_KEYS = (
    "row_id", "entry_id", "image", "shape", "points", "bbox", "area_px",
    "bbox_area_px", "label", "false_positive", "certainty", "by", "time",
    "source")


class RowError(ValueError):
    """A register row is malformed."""


def parse_time(text):
    """Aware datetime from an ISO 8601 string; a trailing Z means UTC.

    Raises ValueError (or TypeError for a non-string). A time with no offset
    is taken as UTC. Works on Python 3.9-3.10, whose fromisoformat has no Z.
    """
    s = text.strip()
    if s.endswith(("Z", "z")):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _number(v):
    return not isinstance(v, bool) and isinstance(v, (int, float)) \
        and math.isfinite(v)


def _nonempty_str(v):
    return isinstance(v, str) and bool(v.strip())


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
             entry_id=None, retracted=False, source_label=None, position=None):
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
    if position is not None:
        row["position"] = position
    return row


def is_position_row(row):
    src = row.get("source")
    return isinstance(src, dict) and src.get("kind") == POSITION_KIND


def _pose_version(v):
    return not isinstance(v, bool) and isinstance(v, int) and v >= 1


def _validate_position(row):
    """Messages name keys only, never a value (a value may be a coordinate)."""
    has = "position" in row
    if is_position_row(row) and not has:
        raise RowError("a position row needs a position")
    if not has:
        return
    if not is_position_row(row):
        raise RowError("position is only allowed on a position row")
    if row.get("retracted"):
        raise RowError("a position row cannot be retracted")
    pos = row["position"]
    if not isinstance(pos, dict):
        raise RowError("position must be an object")
    if "withdrawn" in pos:
        if set(pos) != set(WITHDRAWN_KEYS):
            raise RowError("withdrawn position must have exactly the keys "
                           + ", ".join(WITHDRAWN_KEYS))
        if pos["withdrawn"] is not True:
            raise RowError("position.withdrawn must be true")
    elif set(pos) != set(POSITION_KEYS):
        raise RowError("position must have exactly the keys "
                       + ", ".join(POSITION_KEYS))
    else:
        for key in ("easting", "northing"):
            if not _number(pos[key]):
                raise RowError(f"position.{key} must be a finite number")
        for key in ("crs", "method"):
            if not _nonempty_str(pos[key]):
                raise RowError(f"position.{key} must be a non-empty string")
    if not _pose_version(pos["pose_version"]):
        raise RowError("position.pose_version must be an integer >= 1")


def validate_row(row, frame_wh=None):
    """Raise RowError if the row breaks a schema rule. Never raises anything else."""
    if not isinstance(row, dict):
        raise RowError("row is not a JSON object")
    missing = [k for k in REQUIRED_ROW_KEYS if k not in row]
    if missing:
        raise RowError("missing keys " + ", ".join(missing))
    for key in ("row_id", "entry_id", "image", "by"):
        if not _nonempty_str(row[key]):
            raise RowError(f"{key} must be a non-empty string")
    if not isinstance(row["time"], str):
        raise RowError("time must be a string")
    try:
        parse_time(row["time"])
    except (ValueError, TypeError):
        raise RowError(f"time {row['time']!r} is not an ISO 8601 time") from None
    src = row["source"]
    if not isinstance(src, dict) or not isinstance(src.get("kind"), str) \
            or not isinstance(src.get("ref"), str):
        raise RowError("source must be an object with string kind and ref")
    if not isinstance(row["label"], str) or row["label"] not in LABELS:
        raise RowError(f"unknown label {row['label']!r}")
    if not isinstance(row["false_positive"], bool):
        raise RowError("false_positive must be true or false")
    if "retracted" in row and not isinstance(row["retracted"], bool):
        raise RowError("retracted must be true or false")
    _validate_position(row)
    shape = row.get("shape")
    if not isinstance(shape, str) or shape not in SHAPE_RANK:
        raise RowError(f"unknown shape {shape!r}")
    cert = row.get("certainty")
    if not isinstance(cert, str) or cert not in CERTAINTY_RANK:
        raise RowError(f"unknown certainty {cert!r}")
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
    if row["bbox"] != bbox_of(shape, [list(p) for p in pts]):
        raise RowError("bbox does not match the points")
    for key in ("area_px", "bbox_area_px"):
        v = row[key]
        if shape == "point":
            if v is not None:
                raise RowError(f"{key} must be null for a point")
        elif not _number(v) or v < 0:
            raise RowError(f"{key} must be a number")
    if frame_wh is not None:
        w, h = frame_wh
        for x, y in pts:
            if not (0 <= x <= w and 0 <= y <= h):
                raise RowError(f"point ({x}, {y}) outside the {w}x{h} picture")
