"""Provisional ground positions for register entries, from the pose table.

A position is the entry's pixel (a point, or the centre of the bounding box)
projected onto a flat plane height_m below the camera of the photo's latest
pose (method flat_plane/1). It is stored on a new register row of source
kind "position"; nothing else is changed. Opens no picture or calibration
file. Nothing here prints, logs, or puts a coordinate in an exception.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from symsorter.marks.matching import centre_of
from symsorter.marks.schema import POSITION_KIND, make_row
from symsorter.marks.state import current_entries
from symsorter.review.pose import Pose, project

LOCATE_METHOD = "flat_plane/1"
LOCATE_BY = "marks-locate"
CAMERA_KEYS = ("fx", "fy", "cx", "cy", "k1", "k2", "k3")
# A ray that meets the plane further out than this many heights (about 87
# degrees from nadir) is level to rounding; its position would be nonsense.
MAX_RANGE_HEIGHTS = 20.0


@dataclass
class LocateReport:
    located: int = 0
    up_to_date: int = 0
    no_pose: int = 0
    not_projectable: int = 0
    withdrawn: int = 0


def pose_for(row: dict) -> Pose:
    """A Pose from a pose-table row (the convention of exifpose.poses_from_exif).

    tilt = 90 + gimbal pitch; roll 0 (the gimbal roll is recorded but not
    used by flat_plane/1); yaw = heading_deg. Only the camera's seven numbers
    are used; calibration_source, tangential and the like are ignored.
    """
    camera = {k: float(row["camera"][k]) for k in CAMERA_KEYS}
    return Pose(stem=row["image"], easting=float(row["easting"]),
                northing=float(row["northing"]), h=float(row["height_m"]),
                yaw=float(row["heading_deg"]),
                tilt=90.0 + float(row["gimbal"]["pitch"]), roll=0.0,
                time=0.0, **camera)


def latest_retirements(pose_rows: List[dict]) -> Dict[str, int]:
    """Case-folded stem -> retire row's pose_version, for photos whose latest row retires them."""
    latest: Dict[str, dict] = {}
    for row in pose_rows:
        key = str(row["image"]).casefold()
        have = latest.get(key)
        if have is None or row["pose_version"] > have["pose_version"]:
            latest[key] = row
    return {k: r["pose_version"] for k, r in latest.items()
            if r.get("retired") is True}


def _locate(pose_row: dict, u: float, v: float) -> Optional[Tuple[float, float]]:
    """(easting, northing), or None when this pose cannot place the pixel."""
    try:
        pose = pose_for(pose_row)
        values = (pose.easting, pose.northing, pose.h, pose.yaw, pose.tilt,
                  pose.fx, pose.fy, pose.cx, pose.cy, pose.k1, pose.k2, pose.k3)
        if not all(math.isfinite(x) for x in values) or pose.h <= 0 \
                or pose.fx <= 0 or pose.fy <= 0:
            return None
        e, n = project(pose, float(u), float(v))
    except (ValueError, TypeError, KeyError, ZeroDivisionError, OverflowError):
        return None
    if not (math.isfinite(e) and math.isfinite(n)):
        return None
    if math.hypot(e - pose.easting, n - pose.northing) > MAX_RANGE_HEIGHTS * pose.h:
        return None
    return round(e, 3), round(n, 3)


def _row(flight: str, entry, version: int, position: dict, now: str) -> dict:
    return make_row(
        survey=flight, image=entry.image, shape=entry.shape,
        points=entry.points, label=entry.label, view=entry.view,
        false_positive=entry.false_positive, source_label=entry.source_label,
        certainty="original", by=LOCATE_BY, source_kind=POSITION_KIND,
        source_ref="pose-%d" % version, time=now, time_is_import=True,
        entry_id=entry.entry_id, position=position)


def _withdrawal(flight, entry, version, now):
    return _row(flight, entry, version,
                {"withdrawn": True, "pose_version": version}, now)


def position_rows(flight: str, register_rows: List[dict],
                  poses: Dict[str, dict], now: str,
                  retired: Optional[Dict[str, int]] = None
                  ) -> Tuple[List[dict], LocateReport]:
    """(rows to append, counts) for every current entry.

    `poses` is pose_table.latest_poses(...); `retired` is
    latest_retirements(...) of the same table. An entry gets a new position
    row when it has none at its photo's latest pose_version. A live position
    whose photo's pose was retired, or whose new pose cannot place it, is
    withdrawn by a row {"withdrawn": true, "pose_version": v}.
    """
    retired = retired or {}
    report = LocateReport()
    out: List[dict] = []
    for entry in current_entries(register_rows):
        key = str(entry.image).casefold()
        have = entry.position
        pose = poses.get(key)
        if pose is None:
            if have is not None and key in retired:
                out.append(_withdrawal(flight, entry, retired[key], now))
                report.withdrawn += 1
            else:
                report.no_pose += 1
            continue
        version = pose["pose_version"]
        if have is not None and have["pose_version"] == version:
            report.up_to_date += 1
            continue
        u, v = centre_of(entry.shape, entry.points, entry.bbox)
        got = _locate(pose, u, v)
        if got is None:
            report.not_projectable += 1
            if have is not None:
                out.append(_withdrawal(flight, entry, version, now))
                report.withdrawn += 1
            continue
        out.append(_row(flight, entry, version, {
            "easting": got[0], "northing": got[1], "crs": pose["crs"],
            "pose_version": version, "method": LOCATE_METHOD}, now))
        report.located += 1
    return out, report
