"""Append-only per-survey pose table (marks_pose.jsonl), one row per photo per version.

Line 1 is a header {"schema", "survey"}; every later line is one photo's pose.
A changed pose is a new row with a higher pose_version; nothing is rewritten.
A photo that had a pose and can no longer be posed gets a retire row
{"image", "pose_version", "retired": true, "reason"}: it then has no pose.
Task 7 reads this table only through read_pose_table and latest_poses.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from symsorter.blind.exifpose import parse_dewarp
from symsorter.marks.pose_inputs import (
    REQUIRED_TAGS, Calibration, CalibrationError, PoseError, finite)
from symsorter.marks.utm import to_utm, utm_zone

POSE_SCHEMA = "symsorter.marks_pose/1"
POSE_FILE = "marks_pose.jsonl"
_MODES = ("uncorrected", "corrected")
# Not compared when deciding whether a pose changed: the calibration file is
# compared by calibration_sha256, not by the path it was given as.
_UNVERSIONED = ("pose_version", "written", "calibration")
POSE_KEYS = frozenset((
    "image", "pose_version", "written", "source", "lat", "lon", "easting",
    "northing", "crs", "position_source", "rtk_flag", "absolute_altitude_m",
    "height_raw_m", "height_offset_m", "height_method", "height_m",
    "heading_deg", "flight_yaw_deg", "gimbal", "image_mode", "image_wh",
    "calibration", "calibration_sha256", "camera", "photo_time"))
RETIRE_KEYS = frozenset(("image", "pose_version", "retired", "reason"))


def pose_path(survey_dir: Path) -> Path:
    return Path(survey_dir) / POSE_FILE


def _header_survey(obj: object) -> Optional[str]:
    if not isinstance(obj, dict) or obj.get("schema") != POSE_SCHEMA:
        return None
    survey = obj.get("survey")
    return survey if isinstance(survey, str) and survey else None


def read_pose_table(path: Path, flight: str) -> List[dict]:
    """The table's rows. A missing or empty file reads as []."""
    path = Path(path)
    if not path.exists():
        return []
    if not path.is_file():
        raise PoseError("pose table path is not a file")
    rows: List[dict] = []
    try:
        with path.open("r", encoding="utf-8") as f:
            for n, line in enumerate(f, start=1):
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    raise PoseError("line %d: not valid JSON" % n) from None
                if n == 1:
                    survey = _header_survey(obj)
                    if survey is None:
                        raise PoseError(
                            "line 1: not a %s header" % POSE_SCHEMA)
                    if survey.casefold() != flight.casefold():
                        raise PoseError(
                            "line 1: pose table is for a different survey")
                    continue
                if not _is_pose_row(obj):
                    raise PoseError("%s line %d is not a pose row" % (POSE_FILE, n))
                rows.append(obj)
    except UnicodeDecodeError:
        raise PoseError("pose table is not valid UTF-8") from None
    return rows


def _is_pose_row(obj: object) -> bool:
    if not isinstance(obj, dict):
        return False
    if not isinstance(obj.get("image"), str) or not obj["image"]:
        return False
    version = obj.get("pose_version")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        return False
    if obj.get("retired") is not None or "reason" in obj:
        return set(obj) == RETIRE_KEYS and obj["retired"] is True \
            and isinstance(obj["reason"], str)
    return POSE_KEYS <= set(obj)


def append_pose_rows(path: Path, flight: str, rows: List[dict]) -> int:
    """Append rows in one write (header first when the file is new); return the count."""
    path = Path(path)
    if not rows:
        return 0
    data = path.read_bytes() if path.exists() else b""
    if data and not data.endswith(b"\n"):
        line = data.count(b"\n") + 1
        raise PoseError(
            "line %d: last line has no newline; refusing to append" % line)
    lines = []
    if data:
        first = data.split(b"\n", 1)[0]
        try:
            survey = _header_survey(json.loads(first.decode("utf-8")))
        except (UnicodeDecodeError, ValueError):
            survey = None
        if survey is None:
            raise PoseError("line 1: not a %s header" % POSE_SCHEMA)
        if survey.casefold() != flight.casefold():
            raise PoseError("line 1: pose table is for a different survey")
    else:
        lines.append(json.dumps({"schema": POSE_SCHEMA, "survey": flight}))
    lines.extend(json.dumps(r) for r in rows)
    with path.open("a", encoding="utf-8") as f:
        f.write("".join(line + "\n" for line in lines))
        f.flush()
        os.fsync(f.fileno())
    return len(rows)


def latest_poses(rows: List[dict]) -> Dict[str, dict]:
    """Case-folded image stem -> that photo's row with the highest pose_version.

    A photo whose highest-version row is a retire row has no pose.
    """
    out: Dict[str, dict] = {}
    for row in rows:
        key = str(row["image"]).casefold()
        have = out.get(key)
        if have is None or row["pose_version"] > have["pose_version"]:
            out[key] = row
    return {k: r for k, r in out.items() if r.get("retired") is not True}


def _flag(value) -> Optional[int]:
    number = finite(value)
    if number is None or number != int(number):
        return None
    return int(number)


def position_source(rtk_flag) -> str:
    flag = _flag(rtk_flag)
    if flag == 50:
        return "rtk_fixed"
    if flag == 34:
        return "rtk_float"
    return "gnss"


def image_mode(dewarp_flag) -> Optional[str]:
    flag = _flag(dewarp_flag)
    if flag == 0:
        return "uncorrected"
    if flag == 1:
        return "corrected"
    return None


def _other(mode: str) -> str:
    return "corrected" if mode == "uncorrected" else "uncorrected"


def _sha_of_camera(camera: dict) -> str:
    return hashlib.sha256(
        json.dumps(camera, sort_keys=True).encode("utf-8")).hexdigest()


def camera_for(mode: str, record: dict,
               calibrations: Dict[str, Calibration]) -> Optional[Tuple[str, str, dict]]:
    """(calibration, calibration_sha256, camera), or None when the photo has none usable.

    A supplied file for the photo's mode wins. A file for the other mode only
    is refused. With no files, the photo's own metadata: DewarpData (the
    factory calibration; tangential terms dropped), else for a corrected
    photo only the Calibrated* tags.
    """
    cal = calibrations.get(mode)
    if cal is not None:
        camera = {"fx": cal.fx, "fy": cal.fy, "cx": cal.cx, "cy": cal.cy,
                  "k1": cal.k1, "k2": cal.k2, "k3": cal.k3,
                  "calibration_source": "file"}
        return cal.path, cal.sha256, camera
    if calibrations:
        other = _other(mode)
        raise CalibrationError(
            "photos in %s mode but only the %s calibration was supplied; refused"
            % (mode, other))
    width = finite(record.get("ImageWidth"))
    height = finite(record.get("ImageHeight"))
    if width is None or height is None:
        return None
    dewarp = parse_dewarp(record.get("DewarpData"))
    if dewarp is not None and all(finite(v) is not None for v in dewarp):
        fx, fy, cx_off, cy_off, k1, k2, k3 = dewarp
        if mode == "corrected":
            k1 = k2 = k3 = 0.0
        camera = {"fx": fx, "fy": fy, "cx": width / 2.0 + cx_off,
                  "cy": height / 2.0 + cy_off, "k1": k1, "k2": k2, "k3": k3,
                  "calibration_source": "dewarp_data"}
        if mode == "uncorrected":
            camera["tangential"] = "dropped"
    elif mode == "corrected":
        focal = finite(record.get("CalibratedFocalLength"))
        cx = finite(record.get("CalibratedOpticalCenterX"))
        cy = finite(record.get("CalibratedOpticalCenterY"))
        if focal is None or cx is None or cy is None:
            return None
        camera = {"fx": focal, "fy": focal, "cx": cx, "cy": cy,
                  "k1": 0.0, "k2": 0.0, "k3": 0.0,
                  "calibration_source": "calibrated_tags"}
    else:
        return None  # uncorrected: its distortion is unknown
    return "photo_metadata", _sha_of_camera(camera), camera


@dataclass
class PoseReport:
    photos: int = 0
    written: int = 0
    unchanged: int = 0
    from_table: int = 0
    from_exif: int = 0
    incomplete: int = 0
    no_calibration: int = 0
    unknown_image_mode: int = 0
    calibration_size_mismatch: int = 0
    not_this_survey: int = 0
    rtk_fixed: int = 0
    rtk_float: int = 0
    gnss: int = 0
    uncorrected: int = 0
    corrected: int = 0
    retired: int = 0


def _whole(value: Optional[float]) -> Optional[int]:
    if value is None or value <= 0 or value != int(value):
        return None
    return int(value)


def _required(record: dict) -> Optional[dict]:
    """Parsed required values (DewarpFlag aside), or None when one is missing."""
    out = {}
    for tag in REQUIRED_TAGS:
        if tag == "DewarpFlag":
            continue
        value = finite(record.get(tag))
        if value is None:
            return None
        out[tag] = value
    out["ImageWidth"] = _whole(out["ImageWidth"])
    out["ImageHeight"] = _whole(out["ImageHeight"])
    lat, lon = out["GPSLatitude"], out["GPSLongitude"]
    if out["ImageWidth"] is None or out["ImageHeight"] is None \
            or abs(lat) > 84.0 or abs(lon) > 180.0:
        return None
    return out


def _comparable(row: dict) -> dict:
    return {k: v for k, v in row.items() if k not in _UNVERSIONED}


def build_pose_rows(records: Dict[str, dict], sources: Dict[str, str],
                    offset_m: float, method: str,
                    calibrations: Dict[str, Calibration],
                    existing_rows: List[dict],
                    now: str) -> Tuple[List[dict], PoseReport]:
    """Rows to append (new or changed poses only) and the run's counts.

    `records` is keyed by picture stem (the row's image). Raises
    CalibrationError, and builds nothing, when a photo's mode has no
    calibration file but the other mode has one.

    A photo with a live pose that gets no pose this run (or is not in
    `records` at all, reason "incomplete") gets a retire row; report.retired
    counts them. The caller refuses to write those unless told to retire.
    """
    report = PoseReport()
    latest = latest_poses(existing_rows)
    reasons: Dict[str, str] = {}  # case-folded stem -> why it got no pose
    candidates = []  # (stem, record, parsed, mode)
    for stem in sorted(records):
        record = records[stem]
        report.photos += 1
        if sources.get(stem) == "survey_table":
            report.from_table += 1
        else:
            report.from_exif += 1
        parsed = _required(record)
        if parsed is None:
            report.incomplete += 1
            reasons[stem.casefold()] = "incomplete"
            continue
        mode = image_mode(record.get("DewarpFlag"))
        if mode is None:
            report.unknown_image_mode += 1
            reasons[stem.casefold()] = "unknown_image_mode"
            continue
        candidates.append((stem, record, parsed, mode))
    zone = utm_zone(candidates[0][2]["GPSLongitude"]) if candidates else None
    built = []
    posed = set()
    for stem, record, parsed, mode in candidates:
        cal = calibrations.get(mode)
        if cal is not None and (cal.width, cal.height) != (
                parsed["ImageWidth"], parsed["ImageHeight"]):
            report.calibration_size_mismatch += 1
            reasons[stem.casefold()] = "calibration_size_mismatch"
            continue
        got = camera_for(mode, record, calibrations)
        if got is None:
            report.no_calibration += 1
            reasons[stem.casefold()] = "no_calibration"
            continue
        calibration, sha, camera = got
        lat, lon = parsed["GPSLatitude"], parsed["GPSLongitude"]
        easting, northing, crs = to_utm(lat, lon, zone)
        flag = _flag(record.get("RtkFlag"))
        source = position_source(flag)
        raw = parsed["RelativeAltitude"]
        yaw = parsed["GimbalYawDegree"]
        row = {
            "image": stem,
            "pose_version": 0,
            "written": now,
            "source": sources.get(stem, "exif"),
            "lat": lat, "lon": lon,
            "easting": easting, "northing": northing, "crs": crs,
            "position_source": source,
            "rtk_flag": flag,
            "absolute_altitude_m": finite(record.get("AbsoluteAltitude")),
            "height_raw_m": raw,
            "height_offset_m": offset_m,
            "height_method": method,
            "height_m": raw + offset_m,
            "heading_deg": yaw,
            "flight_yaw_deg": finite(record.get("FlightYawDegree")),
            "gimbal": {"yaw": yaw, "pitch": parsed["GimbalPitchDegree"],
                       "roll": finite(record.get("GimbalRollDegree"))},
            "image_mode": mode,
            "image_wh": [parsed["ImageWidth"], parsed["ImageHeight"]],
            "calibration": calibration,
            "calibration_sha256": sha,
            "camera": camera,
            "photo_time": record.get("DateTimeOriginal") or None,
        }
        setattr(report, source, getattr(report, source) + 1)
        setattr(report, mode, getattr(report, mode) + 1)
        posed.add(stem.casefold())
        old = latest.get(stem.casefold())
        if old is not None and _comparable(old) == _comparable(row):
            report.unchanged += 1
            continue
        built.append(row)
    for key in sorted(latest):
        if key not in posed:
            built.append({"image": latest[key]["image"], "pose_version": 0,
                          "retired": True,
                          "reason": reasons.get(key, "incomplete")})
            report.retired += 1
    version = 1 + max((r["pose_version"] for r in existing_rows), default=0)
    for row in built:
        row["pose_version"] = version
    report.written = len(built)
    return built, report
