"""Build poses from EXIF and fit the height offset from repeat turtle marks.

exiftool supplies the raw rows. Height is RelativeAltitude plus an offset chosen
to minimise the ground spread of the same turtle seen in nearby frames.
"""
from __future__ import annotations

import json
import math
import subprocess
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from symsorter.blind.marks import TURTLE_LABELS, Mark
from symsorter.review.pose import Pose, project

# WGS84 equatorial radius. Local equirectangular metres; no pyproj.
R_EARTH = 6378137.0

SENSOR_MM: Dict[str, Tuple[float, float]] = {
    "FC6310R": (13.2, 8.8),
    "FC6310": (13.2, 8.8),
    "FC6310S": (13.2, 8.8),
}

_REQUIRED_TAGS = (
    "GPSLatitude", "GPSLongitude", "RelativeAltitude", "GimbalYawDegree",
    "GimbalPitchDegree", "Model", "FocalLength", "ImageWidth", "ImageHeight",
    "DateTimeOriginal",
)
# DewarpData and DewarpFlag are optional. Missing DewarpData falls back to the
# sensor table. DewarpFlag 1 means the camera already dewarped the pixels.
_EXIF_TAGS = _REQUIRED_TAGS + ("DewarpData", "DewarpFlag")
_FLOAT_TAGS = (
    "GPSLatitude", "GPSLongitude", "RelativeAltitude", "GimbalYawDegree",
    "GimbalPitchDegree", "FocalLength", "ImageWidth", "ImageHeight",
    "DewarpFlag",
)
_NEEDED = ("SourceFile",) + _REQUIRED_TAGS
_BATCH = 500
_PAIR_FRAMES = (1, 3)  # inclusive frame-index gap in time order
_PAIR_METRES = 4.0


class LocalFrame:
    """Local equirectangular metres about (lat0, lon0). x east, y north."""

    def __init__(self, lat0: float, lon0: float):
        self.lat0 = float(lat0)
        self.lon0 = float(lon0)

    def to_xy(self, lat: float, lon: float) -> Tuple[float, float]:
        lat0 = math.radians(self.lat0)
        x = R_EARTH * math.radians(float(lon) - self.lon0) * math.cos(lat0)
        y = R_EARTH * math.radians(float(lat) - self.lat0)
        return x, y

    def to_latlon(self, x: float, y: float) -> Tuple[float, float]:
        lat0 = math.radians(self.lat0)
        lat = self.lat0 + math.degrees(y / R_EARTH)
        lon = self.lon0 + math.degrees(x / (R_EARTH * math.cos(lat0)))
        return lat, lon


def parse_dewarp(value: object) -> Optional[Tuple[float, float, float, float, float, float, float]]:
    """Parse DJI DewarpData 'date;fx,fy,cx_offset,cy_offset,k1,k2,p1,p2,k3'.

    Returns fx, fy, cx_offset, cy_offset, k1, k2, k3. Tangential p1 and p2 are
    dropped (Pose has no tangential terms). None when value is missing or not
    that shape. Surrounding whitespace is ignored.
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    if ";" not in text:
        return None
    _date, rest = text.split(";", 1)
    parts = [part.strip() for part in rest.split(",")]
    if len(parts) != 9:
        return None
    try:
        fx, fy, cx_off, cy_off, k1, k2, _p1, _p2, k3 = (float(part) for part in parts)
    except ValueError:
        return None
    return fx, fy, cx_off, cy_off, k1, k2, k3


def _as_float(value: object) -> float:
    """Parse a number, including EXIF strings like '+74.90'."""
    if isinstance(value, bool) or value is None:
        raise ValueError("not a number")
    if isinstance(value, (int, float)):
        return float(value)
    return float(str(value).strip())


def _parse_time(value: object) -> float:
    """DateTimeOriginal ('YYYY:MM:DD HH:MM:SS') or a numeric timestamp, as seconds."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    text = str(value).strip()
    for fmt in ("%Y:%m:%d %H:%M:%S.%f", "%Y:%m:%d %H:%M:%S",
                "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(text, fmt).timestamp()
        except ValueError:
            continue
    raise ValueError(f"not a time: {text!r}")


def _coerce(row: dict) -> dict:
    out = dict(row)
    for key in _FLOAT_TAGS:
        if key not in out or out[key] is None or out[key] == "":
            continue
        try:
            out[key] = float(out[key])
        except (TypeError, ValueError):
            continue
    return out


def read_exif(paths: Sequence[Path], tags: Sequence[str] = _EXIF_TAGS) -> List[dict]:
    """exiftool -n -json, in batches of 500. Numeric strings become floats.

    By default DewarpData is requested and left as a string. DewarpFlag is
    requested too and coerced to float when present. Neither tag is required.
    `tags` replaces the tags asked for.
    """
    files = [Path(p) for p in paths]
    rows: List[dict] = []
    for start in range(0, len(files), _BATCH):
        batch = files[start:start + _BATCH]
        cmd = ["exiftool", "-n", "-json",
               *[f"-{tag}" for tag in tags],
               *[str(p) for p in batch]]
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if not proc.stdout.strip():
            raise RuntimeError(proc.stderr.strip() or "exiftool failed")
        rows.extend(_coerce(row) for row in json.loads(proc.stdout))
    return rows


_CSV_SUFFIX = "_survey_area_data.csv"
ROW_SOURCE = "_row_source"  # "csv" or "exif": where read_poses_csv_first got the row
# CSV column -> exiftool -n tag. Position comes from the RTK mark columns:
# Latitude/Longitude in these CSVs are rebuilt from DMS text rounded to 0.01"
# (5-10 cm off); the Mrk columns match exiftool to about 1 mm.
_CSV_COLUMNS = {
    "GPSLatitude": "LatitudeMrk", "GPSLongitude": "LongitudeMrk",
    "RelativeAltitude": "RelativeAltitude", "GimbalYawDegree": "GimbalYawDegree",
    "GimbalPitchDegree": "GimbalPitchDegree", "ImageWidth": "ImageWidth",
    "ImageHeight": "ImageHeight", "DateTimeOriginal": "DateTimeOriginal",
    "DewarpData": "DewarpData", "DewarpFlag": "DewarpFlag",
}
# Constant per camera, absent from the CSV: read once per folder with exiftool.
_CAMERA_TAGS = ("Model", "FocalLength")


def survey_csv(folder: Path) -> Optional[Path]:
    """The folder's '*_survey_area_data.csv', or None (none, or more than one)."""
    found = sorted(Path(folder).glob("*" + _CSV_SUFFIX))
    return found[0] if len(found) == 1 else None


def _csv_rows(csv_path: Path) -> Dict[str, dict]:
    """Rows keyed by frame stem (from NewName, else FileDest), as exiftool-shaped dicts.

    A row missing any position or camera-pose field is left out, so that frame
    falls back to exiftool.
    """
    import csv

    out: Dict[str, dict] = {}
    with open(csv_path, newline="") as handle:
        for raw in csv.DictReader(handle):
            name = (raw.get("NewName") or raw.get("FileDest") or "").strip()
            if not name:
                continue
            row: dict = {}
            for tag, column in _CSV_COLUMNS.items():
                value = (raw.get(column) or "").strip() if tag != "DewarpData" else (raw.get(column) or "")
                if value.strip():
                    row[tag] = value
            if any(tag not in row for tag in _CSV_COLUMNS if tag not in ("DewarpData", "DewarpFlag")):
                continue
            out[Path(name).stem] = row
    return out


def read_poses_csv_first(paths: Sequence[Path], exif=None) -> List[dict]:
    """Pose rows from each folder's survey CSV; exiftool for anything the CSV lacks.

    Model and FocalLength are not in the CSV: they come from one exiftool read
    of the first CSV-matched frame per folder. Frames with no CSV row (or a row
    missing a field), and folders without a CSV, are read with exiftool.
    Row order follows paths. Each row carries ROW_SOURCE ("csv" or "exif").
    """
    exif = exif or read_exif
    files = [Path(p) for p in paths]
    by_folder: Dict[Path, List[Path]] = {}
    for path in files:
        by_folder.setdefault(path.parent, []).append(path)
    got: Dict[Path, dict] = {}
    for folder, members in by_folder.items():
        csv_path = survey_csv(folder)
        table = _csv_rows(csv_path) if csv_path else {}
        matched = [p for p in members if p.stem in table]
        if matched:
            cam = exif([matched[0]])
            cam = cam[0] if cam else {}
            camera = {tag: cam.get(tag) for tag in _CAMERA_TAGS}
            for path in matched:
                row = {"SourceFile": str(path), **table[path.stem], **camera}
                got[path] = {**_coerce(row), ROW_SOURCE: "csv"}
        rest = [p for p in members if p not in got]
        if rest:
            for row in exif(rest):
                got[Path(str(row.get("SourceFile")))] = {**row, ROW_SOURCE: "exif"}
    return [got[p] for p in files if p in got]


def _dewarp_flag_applied(row: dict) -> bool:
    """True when DewarpFlag is 1: the stored pixels are already dewarped."""
    flag = row.get("DewarpFlag")
    if flag is None or flag == "":
        return False
    try:
        return int(float(flag)) == 1
    except (TypeError, ValueError):
        return False


def _stem(row: dict) -> str:
    return Path(str(row.get("SourceFile") or "")).stem


def _incomplete(row: dict) -> bool:
    for key in _NEEDED:
        if key not in row or row[key] is None or row[key] == "":
            return True
    return False


def poses_from_exif(
    rows: Sequence[dict], frame: LocalFrame, offset: float,
) -> Tuple[Dict[str, Pose], List[str], Dict[str, str]]:
    """Poses keyed by frame stem, stems dropped for a missing field, and the camera source.

    h = RelativeAltitude + offset, tilt = 90 + gimbal pitch, roll = 0.
    When DewarpData parses, fx, fy, cx, cy, k1, k2, k3 come from it
    (cx = W/2 + cx_offset, cy = H/2 + cy_offset), except when DewarpFlag is 1:
    the camera has already dewarped the pixels, so k1 = k2 = k3 = 0 while
    fx, fy, cx, cy stay. DewarpFlag 0 or absent keeps k. Otherwise the nominal
    sensor-table camera is used: fx = fy = focal_length / sensor_width * image_width,
    cx, cy = W/2, H/2, k = 0.
    The third dict maps each kept stem to "dewarp" or "nominal".
    An unknown Model raises ValueError naming that model.
    """
    poses: Dict[str, Pose] = {}
    dropped: List[str] = []
    sources: Dict[str, str] = {}
    for row in rows:
        stem = _stem(row)
        if _incomplete(row):
            dropped.append(stem)
            continue
        try:
            lat = _as_float(row["GPSLatitude"])
            lon = _as_float(row["GPSLongitude"])
            rel = _as_float(row["RelativeAltitude"])
            yaw = _as_float(row["GimbalYawDegree"])
            pitch = _as_float(row["GimbalPitchDegree"])
            focal = _as_float(row["FocalLength"])
            width = _as_float(row["ImageWidth"])
            height = _as_float(row["ImageHeight"])
            time = _parse_time(row["DateTimeOriginal"])
        except (TypeError, ValueError):
            dropped.append(stem)
            continue
        model = str(row["Model"]).strip()
        if model not in SENSOR_MM:
            raise ValueError(f"unknown camera model {model}")
        dewarp = parse_dewarp(row.get("DewarpData"))
        if dewarp is None:
            sensor_w = SENSOR_MM[model][0]
            fx = fy = focal / sensor_w * width
            cx, cy = width / 2.0, height / 2.0
            k1 = k2 = k3 = 0.0
            sources[stem] = "nominal"
        else:
            fx, fy, cx_off, cy_off, k1, k2, k3 = dewarp
            if _dewarp_flag_applied(row):
                k1 = k2 = k3 = 0.0
            cx = width / 2.0 + cx_off
            cy = height / 2.0 + cy_off
            sources[stem] = "dewarp"
        east, north = frame.to_xy(lat, lon)
        poses[stem] = Pose(
            stem, east, north, rel + float(offset), yaw, 90.0 + pitch, 0.0,
            fx, fy, cx, cy, k1, k2, k3, time,
        )
    return poses, dropped, sources


def flights(poses: Dict[str, Pose]) -> Dict[str, int]:
    """Flight index per stem. A new flight starts when the time gap exceeds 60 s."""
    ordered = sorted(poses.values(), key=lambda p: p.time)
    out: Dict[str, int] = {}
    index = 0
    prev: Optional[float] = None
    for pose in ordered:
        if prev is not None and pose.time - prev > 60.0:
            index += 1
        out[pose.stem] = index
        prev = pose.time
    return out


def _frame_index(poses: Dict[str, Pose], flight_of: Dict[str, int]) -> Dict[str, int]:
    """Position of each stem in its flight's time order."""
    grouped: Dict[int, List[Pose]] = {}
    for pose in poses.values():
        grouped.setdefault(flight_of[pose.stem], []).append(pose)
    index: Dict[str, int] = {}
    for group in grouped.values():
        for i, pose in enumerate(sorted(group, key=lambda p: p.time)):
            index[pose.stem] = i
    return index


def _repeat_pairs(poses: Dict[str, Pose], marks: Sequence[Mark]) -> List[Tuple[Mark, Mark]]:
    """Same-label turtle marks, 1–3 frames apart, mutual nearest neighbours within 4 m.

    Neighbours are measured on the ground with these poses (the offset-0 poses).
    The pair list is fixed; later offsets only rescore it.
    """
    flight_of = flights(poses)
    index = _frame_index(poses, flight_of)
    by_flight: Dict[int, List[Tuple[Mark, float, float]]] = {}
    for mark in marks:
        if mark.label not in TURTLE_LABELS or mark.frame not in poses:
            continue
        east, north = project(poses[mark.frame], mark.u, mark.v)
        by_flight.setdefault(flight_of[mark.frame], []).append((mark, east, north))

    pairs: List[Tuple[Mark, Mark]] = []
    for items in by_flight.values():
        nearest: Dict[str, str] = {}
        by_id = {mark.mark_id: mark for mark, _, _ in items}
        for mark, east, north in items:
            best_id: Optional[str] = None
            best_d: Optional[float] = None
            for other, oe, on in items:
                if other.mark_id == mark.mark_id or other.label != mark.label:
                    continue
                apart = abs(index[mark.frame] - index[other.frame])
                if apart < _PAIR_FRAMES[0] or apart > _PAIR_FRAMES[1]:
                    continue
                dist = math.hypot(east - oe, north - on)
                if dist > _PAIR_METRES:
                    continue
                if best_d is None or dist < best_d or (dist == best_d and other.mark_id < best_id):
                    best_d = dist
                    best_id = other.mark_id
            if best_id is not None:
                nearest[mark.mark_id] = best_id
        seen = set()
        for left, right in nearest.items():
            if nearest.get(right) != left:
                continue
            key = tuple(sorted((left, right)))
            if key in seen:
                continue
            seen.add(key)
            pairs.append((by_id[left], by_id[right]))
    return pairs


def _median_spread(poses: Dict[str, Pose], pairs: Sequence[Tuple[Mark, Mark]]) -> float:
    dists = []
    for left, right in pairs:
        e1, n1 = project(poses[left.frame], left.u, left.v)
        e2, n2 = project(poses[right.frame], right.u, right.v)
        dists.append(math.hypot(e1 - e2, n1 - n2))
    return float(np.median(dists))


def _poses_at(base: Dict[str, Pose], offset: float) -> Dict[str, Pose]:
    """base is the offset-0 poses; only height changes with the offset."""
    if offset == 0.0:
        return base
    return {stem: replace(pose, h=pose.h + offset) for stem, pose in base.items()}


def fit_height_offset(
    rows: Sequence[dict],
    frame: LocalFrame,
    marks: Sequence[Mark],
    grid: np.ndarray = np.arange(-5, 15.01, 0.5),
    min_pairs: int = 10,
) -> Tuple[Optional[float], dict]:
    """Offset (metres) minimising the median ground distance of fixed repeat pairs.

    Pairs are chosen at offset 0. Returns (None, info) when fewer than min_pairs
    qualify. info has pairs (count), spread_at_0 and spread_best (metres, or None).
    """
    base, _dropped, _sources = poses_from_exif(rows, frame, 0.0)
    pairs = _repeat_pairs(base, marks)
    info: dict = {"pairs": len(pairs), "spread_at_0": None, "spread_best": None}
    if len(pairs) < min_pairs:
        return None, info
    info["spread_at_0"] = _median_spread(base, pairs)
    scores = [_median_spread(_poses_at(base, float(off)), pairs) for off in grid]
    best = int(np.argmin(scores))
    info["spread_best"] = float(scores[best])
    return float(grid[best]), info
