"""Inputs of the pose table: survey table, EXIF, height offsets, calibration files.

No message raised here holds a value read from a file (a position, height or
offset): only a file, line or key name. Sealed rows of a mixed table are
dropped after reading only their name or flight cell.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from symsorter.blind.exifpose import read_exif
from symsorter.marks.sealed import (
    Seal, open_rows, site_day_of_flight, site_day_of_stem)


class PoseError(ValueError):
    """An input of the pose table, or the table itself, is unusable."""


class CalibrationError(PoseError):
    """A calibration file is unusable, or does not fit the photos."""


PHOTO_TAGS = (
    "GPSLatitude", "GPSLongitude", "RelativeAltitude", "AbsoluteAltitude",
    "GimbalYawDegree", "GimbalPitchDegree", "GimbalRollDegree",
    "FlightYawDegree", "RtkFlag", "DewarpFlag", "DewarpData",
    "CalibratedFocalLength", "CalibratedOpticalCenterX",
    "CalibratedOpticalCenterY", "ImageWidth", "ImageHeight",
    "DateTimeOriginal",
)

# Tag -> survey table columns, in order of preference. The Mrk columns are the
# unrounded RTK-mark position; the table's Easting/Northing are never read.
TABLE_COLUMNS: Dict[str, Tuple[str, ...]] = {
    tag: (tag,) for tag in PHOTO_TAGS}
TABLE_COLUMNS["GPSLatitude"] = ("LatitudeMrk", "Latitude")
TABLE_COLUMNS["GPSLongitude"] = ("LongitudeMrk", "Longitude")

REQUIRED_TAGS = (
    "GPSLatitude", "GPSLongitude", "RelativeAltitude", "GimbalYawDegree",
    "GimbalPitchDegree", "DewarpFlag", "ImageWidth", "ImageHeight",
)

NAME_COLUMNS = ("NewName", "FileDest")
CALIBRATION_SCHEMA = "symsorter.camera_calibration/1"
_CAL_NUMBERS = ("fx", "fy", "cx", "cy", "k1", "k2", "k3")


def _cell(row: Any, key: str) -> str:
    """A cell as stripped text, '' when absent. Works on rows without .get."""
    try:
        value = row[key]
    except KeyError:
        return ""
    return "" if value is None else str(value).strip()


def picture_stem(name: str) -> str:
    """File name (/ or backslash paths) without its extension, case kept."""
    base = name.replace("\\", "/").split("/")[-1].strip()
    dot = base.rfind(".")
    return base[:dot] if dot > 0 else base


def stem_of_this_survey(stem: str, flight: str, seal: Seal) -> bool:
    """False for a sealed stem, one that does not parse, or another site or day."""
    if seal.is_sealed_stem(stem):
        return False
    want = site_day_of_flight(flight)
    return want is not None and site_day_of_stem(stem) == want


def table_records(csv_path: Path, flight: str,
                  seal: Seal) -> Tuple[Dict[str, dict], int]:
    """({case-folded stem: {tag: text}}, rows dropped as not this survey).

    The name cell (NewName, else FileDest) is judged before any other cell
    of its row is read. Empty cells are left out of a record.
    """
    out: Dict[str, dict] = {}
    dropped = 0
    with open(csv_path, newline="", encoding="utf-8-sig") as handle:
        for n, row in enumerate(csv.DictReader(handle), start=2):
            name = ""
            for column in NAME_COLUMNS:
                name = _cell(row, column)
                if name:
                    break
            stem = picture_stem(name)
            if not stem_of_this_survey(stem, flight, seal):
                dropped += 1
                continue
            key = stem.casefold()
            if key in out:
                raise PoseError(
                    "survey table line %d: picture listed twice" % n)
            record = {}
            for tag, columns in TABLE_COLUMNS.items():
                for column in columns:
                    text = _cell(row, column)
                    if text:
                        record[tag] = text
                        break
            out[key] = record
    return out, dropped


def exif_records(paths: List[Path], exif=read_exif) -> Dict[str, dict]:
    """{case-folded stem: {tag: text}} from exif(paths, tags=PHOTO_TAGS)."""
    out: Dict[str, dict] = {}
    if not paths:
        return out
    for row in exif(list(paths), tags=PHOTO_TAGS):
        stem = picture_stem(str(row.get("SourceFile") or ""))
        record = {}
        for tag in PHOTO_TAGS:
            value = row.get(tag)
            if value is None or isinstance(value, (dict, list)):
                continue
            text = str(value).strip()
            if text:
                record[tag] = text
        out[stem.casefold()] = record
    return out


def finite(text: Any) -> Optional[float]:
    """A finite float from a number or numeric text, else None."""
    if text is None or isinstance(text, bool):
        return None
    try:
        value = float(str(text).strip())
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def read_height_offset(path: Path, flight: str,
                       seal: Seal) -> Optional[Tuple[float, str]]:
    """(offset_m, method) for the flight, or None when it has no row."""
    return read_offsets(path, flight, seal)[0]


def read_offsets(path: Path, flight: str,
                 seal: Seal) -> Tuple[Optional[Tuple[float, str]], int]:
    """((offset_m, method) or None, rows whose flight name could not be read).

    Each row's flight cell is read first. A row whose flight does not parse
    is counted and dropped; sealed rows are dropped silently, uncounted.
    No offset or method is read before that.
    """
    want = flight.strip().casefold()
    unreadable = 0
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = [c for c in ("flight", "offset_m", "method")
                   if c not in (reader.fieldnames or [])]
        if missing:
            missing_columns = ", ".join(missing)
            raise PoseError(
                "offsets file lacks column(s) %s" % missing_columns)
        readable = []
        for row in reader:
            if site_day_of_flight(_cell(row, "flight")) is None:
                unreadable += 1
                continue
            readable.append(row)
        found = [row for row in open_rows(readable, seal, flight_key="flight",
                                          stem_key=None)
                 if _cell(row, "flight").casefold() == want]
    if not found:
        return None, unreadable
    if len(found) > 1:
        raise PoseError("the flight has more than one row in the offsets file")
    offset = finite(_cell(found[0], "offset_m"))
    if offset is None:
        raise PoseError(
            "offset_m of the flight's row in the offsets file is not a finite number")
    method = _cell(found[0], "method")
    if not method:
        raise PoseError("method of the flight's row in the offsets file is empty")
    return (offset, method), unreadable


@dataclass(frozen=True)
class Calibration:
    path: str
    sha256: str
    image_mode: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float
    k2: float
    k3: float


def _json_number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def load_calibration(path: Path, image_mode: str) -> Calibration:
    """Read a symsorter.camera_calibration/1 file supplied for `image_mode`."""
    what = "the %s calibration file" % image_mode
    try:
        data = Path(path).read_bytes()
    except OSError:
        raise CalibrationError("cannot read %s" % what) from None
    try:
        obj = json.loads(data.decode("utf-8"),
                         parse_constant=lambda name: float("nan"))
    except (UnicodeDecodeError, ValueError):
        raise CalibrationError("%s is not valid JSON" % what) from None
    if not isinstance(obj, dict) or obj.get("schema") != CALIBRATION_SCHEMA:
        raise CalibrationError(
            "%s does not have schema %s" % (what, CALIBRATION_SCHEMA))
    if obj.get("image_mode") != image_mode:
        raise CalibrationError("%s is for another image mode" % what)
    size = {}
    for key in ("width", "height"):
        value = _json_number(obj.get(key))
        if value is None or value <= 0 or value != int(value):
            raise CalibrationError(
                "%s: key %s missing or not a positive whole number" % (what, key))
        size[key] = int(value)
    numbers = {}
    for key in _CAL_NUMBERS:
        value = _json_number(obj.get(key))
        if value is None:
            raise CalibrationError(
                "%s: key %s missing or not a finite number" % (what, key))
        numbers[key] = value
    for key in ("p1", "p2"):
        if key in obj and _json_number(obj[key]) != 0.0:
            raise CalibrationError(
                "%s: key %s must be 0 or absent (no tangential terms)" % (what, key))
    return Calibration(
        path=str(path), sha256=hashlib.sha256(data).hexdigest(),
        image_mode=image_mode, width=size["width"], height=size["height"],
        **numbers)
