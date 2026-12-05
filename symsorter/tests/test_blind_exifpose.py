"""EXIF pose, local frame, and height-offset fit. Synthetic survey only, plus one LAKE read."""
from __future__ import annotations

from pathlib import Path

import pytest

from symsorter.blind.exifpose import (
    LocalFrame, fit_height_offset, parse_dewarp, poses_from_exif, read_exif,
)
from symsorter.blind.marks import Mark
from symsorter.review.pose import Pose, project, unproject

LAKE = Path("/mnt/raid/fielddata1/Nick/turtle_stuff/surveys/AU/LAKE/LAKE_20230502T1441")

# date;fx,fy,cx_offset,cy_offset,k1,k2,p1,p2,k3
DEWARP_EXAMPLE = (
    "2019-06-27;3662.86,3656.26,-20.92,-6.99,-0.262478,0.115395,"
    "0.000433033,0.000161658,-0.0442181"
)
_DEWARP_EXPECTED = (
    3662.86, 3656.26, -20.92, -6.99, -0.262478, 0.115395, -0.0442181,
)


def test_unproject_roundtrip():
    pixels = [(0.0, 0.0), (2736.0, 1824.0), (5000.0, 3000.0)]
    for tilt in (0.0, 5.0):
        for yaw in (0.0, 37.0, -83.8):
            for k1 in (0.0, 0.01):
                p = Pose(
                    "f", 1000.0, 2000.0, 80.0, yaw, tilt, 0.0,
                    3648.0, 3648.0, 2736.0, 1824.0, k1, 0.0, 0.0, 0.0,
                )
                for u, v in pixels:
                    e, n = project(p, u, v)
                    u2, v2 = unproject(p, e, n)
                    assert (u2, v2) == pytest.approx((u, v), abs=0.01)


def _lake_row(**over):
    row = {
        "SourceFile": "frame.JPG",
        "Model": "FC6310R",
        "FocalLength": 8.8,
        "RelativeAltitude": "+74.90",
        "GimbalPitchDegree": -88.0,
        "GimbalYawDegree": -83.8,
        "ImageWidth": 5472,
        "ImageHeight": 3648,
        "GPSLatitude": 0.0,
        "GPSLongitude": 0.0,
        "DateTimeOriginal": "2023:05:02 14:41:00",
    }
    row.update(over)
    return row


def test_parse_dewarp_example():
    expected = pytest.approx(_DEWARP_EXPECTED)
    assert parse_dewarp(DEWARP_EXAMPLE) == expected
    # exiftool prefixes a space
    assert parse_dewarp(" " + DEWARP_EXAMPLE) == expected


def test_poses_from_exif_lake_row():
    poses, dropped, sources = poses_from_exif([_lake_row()], LocalFrame(0.0, 0.0), 7.0)
    assert dropped == []
    assert sources == {"frame": "nominal"}
    p = poses["frame"]
    assert p.h == pytest.approx(81.9)
    assert p.tilt == pytest.approx(2.0)
    assert p.fx == pytest.approx(3648.0)
    assert p.cx == pytest.approx(2736.0)


def test_poses_from_exif_dewarp_intrinsics():
    poses, dropped, sources = poses_from_exif(
        [_lake_row(DewarpData=DEWARP_EXAMPLE)], LocalFrame(0.0, 0.0), 0.0,
    )
    assert dropped == []
    assert sources == {"frame": "dewarp"}
    p = poses["frame"]
    fx, fy, cx_off, cy_off, k1, k2, k3 = _DEWARP_EXPECTED
    assert p.fx == pytest.approx(fx)
    assert p.fy == pytest.approx(fy)
    assert p.cx == pytest.approx(5472 / 2 + cx_off)
    assert p.cy == pytest.approx(3648 / 2 + cy_off)
    assert p.k1 == pytest.approx(k1)
    assert p.k2 == pytest.approx(k2)
    assert p.k3 == pytest.approx(k3)


def test_dewarp_flag_zero_keeps_radial():
    """DewarpFlag 0 means the file is still distorted, so k1–k3 stay."""
    poses, dropped, sources = poses_from_exif(
        [_lake_row(DewarpData=DEWARP_EXAMPLE, DewarpFlag=0)],
        LocalFrame(0.0, 0.0), 0.0,
    )
    assert dropped == []
    assert sources == {"frame": "dewarp"}
    pose = poses["frame"]
    fx, fy, cx_off, cy_off, k1, k2, k3 = _DEWARP_EXPECTED
    assert pose.fx == pytest.approx(fx)
    assert pose.fy == pytest.approx(fy)
    assert pose.cx == pytest.approx(5472 / 2 + cx_off)
    assert pose.cy == pytest.approx(3648 / 2 + cy_off)
    assert pose.k1 == pytest.approx(k1)
    assert pose.k2 == pytest.approx(k2)
    assert pose.k3 == pytest.approx(k3)


def test_dewarp_flag_one_zeros_radial():
    """DewarpFlag 1 means the camera already applied the distortion, so k = 0.

    fx, fy, cx and cy still come from DewarpData. A string flag is the same as 1.
    """
    for flag in (1, "1", 1.0):
        poses, dropped, sources = poses_from_exif(
            [_lake_row(DewarpData=DEWARP_EXAMPLE, DewarpFlag=flag)],
            LocalFrame(0.0, 0.0), 0.0,
        )
        assert dropped == []
        assert sources == {"frame": "dewarp"}
        pose = poses["frame"]
        fx, fy, cx_off, cy_off, _k1, _k2, _k3 = _DEWARP_EXPECTED
        assert pose.fx == pytest.approx(fx)
        assert pose.fy == pytest.approx(fy)
        assert pose.cx == pytest.approx(5472 / 2 + cx_off)
        assert pose.cy == pytest.approx(3648 / 2 + cy_off)
        assert (pose.k1, pose.k2, pose.k3) == (0.0, 0.0, 0.0)


def test_exif_tags_include_dewarp_flag():
    from symsorter.blind import exifpose
    assert "DewarpFlag" in exifpose._EXIF_TAGS
    assert "DewarpFlag" not in exifpose._REQUIRED_TAGS


def test_poses_from_exif_nominal_without_dewarp():
    poses, dropped, sources = poses_from_exif([_lake_row()], LocalFrame(0.0, 0.0), 0.0)
    assert dropped == []
    assert sources == {"frame": "nominal"}
    p = poses["frame"]
    assert p.fx == pytest.approx(3648.0)
    assert p.fy == pytest.approx(3648.0)
    assert p.cx == pytest.approx(2736.0)
    assert p.cy == pytest.approx(1824.0)
    assert (p.k1, p.k2, p.k3) == (0.0, 0.0, 0.0)


def test_missing_gps_dropped():
    row = _lake_row()
    del row["GPSLatitude"]
    poses, dropped, sources = poses_from_exif([row], LocalFrame(0.0, 0.0), 0.0)
    assert poses == {}
    assert dropped == ["frame"]
    assert sources == {}


def test_unknown_model_raises():
    with pytest.raises(ValueError, match="NOT-A-CAMERA"):
        poses_from_exif([_lake_row(Model="NOT-A-CAMERA")], LocalFrame(0.0, 0.0), 0.0)


def _planted(n_frames: int = 20, n_turtles: int = 30, k1: float = 0.0):
    """Nadir frames every 30 m north. Turtles sit in consecutive-frame overlap.

    k1 != 0 renders marks with that radial term and writes a DewarpData string
    carrying the same fx, fy, cx, cy and k1 (k2 = k3 = 0).
    """
    width, height = 4000, 2000
    focal, sensor_w = 8.8, 13.2
    fx = float(f"{focal / sensor_w * width:.10f}")
    k1 = float(f"{k1:.10f}")
    origin = LocalFrame(0.0, 0.0)
    true_h = 67.0  # RelativeAltitude 60 + offset 7
    rows = []
    true_poses = {}
    dewarp = f"2020-01-01;{fx:.10f},{fx:.10f},0,0,{k1:.10f},0,0,0,0" if k1 else None
    for i in range(n_frames):
        east, north = 0.0, i * 30.0
        lat, lon = origin.to_latlon(east, north)
        stem = f"f{i:02d}"
        true_poses[stem] = Pose(
            stem, east, north, true_h, 0.0, 0.0, 0.0,
            fx, fx, width / 2, height / 2, k1, 0.0, 0.0, float(i),
        )
        row = {
            "SourceFile": f"{stem}.JPG",
            "Model": "FC6310R",
            "FocalLength": focal,
            "RelativeAltitude": 60.0,
            "GimbalPitchDegree": -90.0,
            "GimbalYawDegree": 0.0,
            "ImageWidth": width,
            "ImageHeight": height,
            "GPSLatitude": lat,
            "GPSLongitude": lon,
            "DateTimeOriginal": f"2020:01:01 00:00:{i * 2:02d}",
        }
        if dewarp is not None:
            row["DewarpData"] = dewarp
        rows.append(row)
    marks = []
    per_frame: dict[str, int] = {}
    # two turtles per overlap, across-track so they are not each other's neighbour
    gaps = (n_turtles + 1) // 2
    for gap in range(gaps):
        for east in (-8.0, 8.0):
            if len(marks) // 2 >= n_turtles:
                break
            north = gap * 30.0 + 15.0
            for fi in (gap, gap + 1):
                stem = f"f{fi:02d}"
                u, v = unproject(true_poses[stem], east, north)
                k = per_frame.get(stem, 0)
                per_frame[stem] = k + 1
                marks.append(Mark(stem, "turtle_surface", u, v, f"{stem}#{k}"))
    return rows, origin, marks


def test_fit_height_offset_recovers_planted():
    rows, origin, marks = _planted()
    assert len(marks) == 60  # 30 turtles, each seen in two frames
    offset, info = fit_height_offset(rows, origin, marks)
    assert offset == pytest.approx(7.0, abs=0.5)
    assert info["spread_best"] < info["spread_at_0"]


def test_fit_height_offset_recovers_planted_with_distortion():
    """Same planted +7 m, but marks are rendered with k1=-0.26 and that calibration is supplied."""
    rows, origin, marks = _planted(k1=-0.26)
    offset, info = fit_height_offset(rows, origin, marks)
    assert offset == pytest.approx(7.0, abs=0.5)
    assert info["spread_best"] < info["spread_at_0"]


def test_fit_too_few_pairs_none():
    rows, origin, marks = _planted(n_frames=2, n_turtles=1)
    offset, info = fit_height_offset(rows, origin, marks)
    assert offset is None
    assert info["pairs"] == 1
    assert info["spread_at_0"] is None
    assert info["spread_best"] is None


@pytest.mark.skipif(not LAKE.is_dir(), reason="LAKE survey not mounted")
def test_read_exif_lake_frame():
    frame = next(p for p in sorted(LAKE.iterdir()) if p.suffix.lower() == ".jpg")
    rows = read_exif([frame])
    assert len(rows) == 1
    row = rows[0]
    assert row["Model"] == "FC6310R"
    assert isinstance(row["RelativeAltitude"], float)
    dewarp = row.get("DewarpData")
    assert isinstance(dewarp, str) and parse_dewarp(dewarp) is not None
