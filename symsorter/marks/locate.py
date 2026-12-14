"""Provisional ground positions for register entries, from the pose table.

A position is the entry's pixel (a point, or the centre of the bounding box)
projected onto a flat plane height_m below the camera of the photo's latest
pose (method flat_plane_gc/1). The pose's heading_deg is taken as a TRUE-north
bearing (an assumption still to be confirmed on real photos) and is turned
into a UTM grid bearing by subtracting the meridian convergence. It is stored on a new register row of source
kind "position"; nothing else is changed. Opens no picture or calibration
file. Nothing here prints, logs, or puts a coordinate in an exception.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from symsorter.marks.matching import centre_of
from symsorter.marks.pose_inputs import PoseError
from symsorter.marks.schema import POSITION_KIND, make_row
from symsorter.marks.state import current_entries, latest_position_rows
from symsorter.marks.utm import grid_convergence
from symsorter.review.pose import Pose, project

LOCATE_METHOD = "flat_plane_gc/1"
LOCATE_BY = "marks-locate"
CAMERA_KEYS = ("fx", "fy", "cx", "cy", "k1", "k2", "k3")
# Furthest a located point may lie from the camera, in heights (about 87 degrees from nadir).
MAX_RANGE_HEIGHTS = 20.0
_UTM_CRS = re.compile(r"EPSG:32[67](\d\d)")


@dataclass
class LocateReport:
    located: int = 0
    moved: int = 0
    up_to_date: int = 0
    no_pose: int = 0
    not_projectable: int = 0
    withdrawn: int = 0


def pose_for(row: dict) -> Pose:
    """A Pose in the UTM grid from a pose-table row (exifpose.poses_from_exif's convention).

    tilt = 90 + gimbal pitch; roll 0 (the gimbal roll is recorded but not
    used); yaw = heading_deg (true north) minus the grid convergence at the
    row's lat/lon in its crs zone. Only the camera's seven numbers are used;
    calibration_source, tangential and the like are ignored.
    """
    camera = {k: float(row["camera"][k]) for k in CAMERA_KEYS}
    match = _UTM_CRS.fullmatch(str(row["crs"]))
    if match is None or not 1 <= int(match.group(1)) <= 60:
        raise PoseError("pose row crs is not a WGS84 UTM zone")
    gamma = grid_convergence(float(row["lat"]), float(row["lon"]),
                             int(match.group(1)))
    return Pose(stem=row["image"], easting=float(row["easting"]),
                northing=float(row["northing"]), h=float(row["height_m"]),
                yaw=float(row["heading_deg"]) - gamma,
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
    """(easting, northing), or None when this pose cannot place the pixel.

    Only "cannot place" becomes None: a pose with no usable plane or camera
    (non-finite values, height or focal length not above 0), a ray at or
    above the horizon (project's ValueError) or one meeting the plane beyond
    MAX_RANGE_HEIGHTS. Anything else (a missing key, a wrong type) is a bug
    or a broken table and propagates.
    """
    pose = pose_for(pose_row)
    values = (pose.easting, pose.northing, pose.h, pose.yaw, pose.tilt,
              pose.fx, pose.fy, pose.cx, pose.cy, pose.k1, pose.k2, pose.k3)
    if not all(math.isfinite(x) for x in values) or pose.h <= 0 \
            or pose.fx <= 0 or pose.fy <= 0:
        return None
    try:
        e, n = project(pose, float(u), float(v))
    except ValueError:  # project: "ray points at or above the horizon"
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


def _pixel(shape, points, bbox):
    u, v = centre_of(shape, points, bbox)
    return round(float(u), 3), round(float(v), 3)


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
    row when it has none at its photo's latest pose_version (located), or
    when its pixel (centre_of) differs from the pixel its position at that
    version was computed from (moved). A live position whose photo's pose
    was retired, or whose new pose cannot place it, is withdrawn by a row
    {"withdrawn": true, "pose_version": v}.
    """
    retired = retired or {}
    report = LocateReport()
    out: List[dict] = []
    behind = latest_position_rows(register_rows)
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
        pixel = _pixel(entry.shape, entry.points, entry.bbox)
        moved = False
        if have is not None and have["pose_version"] == version:
            src = behind[entry.entry_id]
            if _pixel(src["shape"], src["points"], src["bbox"]) == pixel:
                report.up_to_date += 1
                continue
            moved = True
        got = _locate(pose, pixel[0], pixel[1])
        if got is None:
            report.not_projectable += 1
            if have is not None:
                out.append(_withdrawal(flight, entry, version, now))
                report.withdrawn += 1
            continue
        out.append(_row(flight, entry, version, {
            "easting": got[0], "northing": got[1], "crs": pose["crs"],
            "pose_version": version, "method": LOCATE_METHOD}, now))
        if moved:
            report.moved += 1
        else:
            report.located += 1
    return out, report
