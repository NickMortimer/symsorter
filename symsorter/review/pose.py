"""Per-photo pose table and pixel-to-ground projection (direct georeferencing, flat plane).

Ported from the direct-georeferencing skill (georef.py: undistort, project). Pure Python, no Qt/pandas.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

REQUIRED = ("image", "easting", "northing", "h", "yaw", "tilt", "roll",
            "fx", "fy", "cx", "cy", "time")


@dataclass(frozen=True)
class Pose:
    stem: str
    easting: float
    northing: float
    h: float          # height above the surface (already corrected), metres
    yaw: float        # heading of the image top, degrees clockwise from north
    tilt: float       # degrees from nadir, + swings the view forward
    roll: float       # degrees, + swings the view right
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float
    k2: float
    k3: float
    time: float       # seconds


def _parse_time(s: str) -> float:
    s = s.strip()
    try:
        return float(s)
    except ValueError:
        return datetime.fromisoformat(s.replace("Z", "+00:00").replace("z", "+00:00")).timestamp()


def read_pose_csv(path: Path) -> Dict[str, Pose]:
    """stem -> Pose. `image` may be a file name or a stem; k1..k3 optional (0).
    ValueError names the file, line and column of a bad cell, and a stem listed twice."""
    name = Path(path).name
    out: Dict[str, Pose] = {}
    first_line: Dict[str, int] = {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rd = csv.DictReader(fh)
        missing = [c for c in REQUIRED if c not in (rd.fieldnames or [])]
        if missing:
            raise ValueError(f"pose csv {name} lacks columns {missing}")
        for row in rd:
            line = rd.line_num

            def cell(col: str, parse=float, default=None):
                raw = row.get(col)
                if default is not None and (raw is None or not raw.strip()):
                    return default
                try:
                    return parse(raw)
                except (AttributeError, TypeError, ValueError):
                    # the value itself is not echoed: it may be a coordinate
                    what = "a number" if parse is float else "a time"
                    raise ValueError(f"pose csv {name} line {line}, column {col!r}: "
                                     f"not {what}") from None

            stem = Path((row["image"] or "").strip()).stem
            if not stem:
                raise ValueError(f"pose csv {name} line {line}, column 'image': empty")
            if stem in first_line:
                raise ValueError(f"pose csv {name}: image {stem!r} on line {line} is already "
                                 f"on line {first_line[stem]}")
            first_line[stem] = line
            num = {c: cell(c) for c in REQUIRED[1:-1]}
            k = {c: cell(c, default=0.0) for c in ("k1", "k2", "k3")}
            out[stem] = Pose(stem, time=cell("time", _parse_time), **num, **k)
    return out


def _undistort(xd: float, yd: float, k1: float, k2: float, k3: float, iters: int = 30):
    """Invert r_d = r (1 + k1 r^2 + k2 r^4 + k3 r^6) by Newton steps."""
    rd = math.hypot(xd, yd)
    if rd == 0:
        return xd, yd
    r = rd
    for _ in range(iters):
        f = r * (1 + k1 * r**2 + k2 * r**4 + k3 * r**6) - rd
        df = 1 + 3 * k1 * r**2 + 5 * k2 * r**4 + 7 * k3 * r**6
        if abs(df) < 1e-6:
            df = 1e-6
        r -= f / df
    s = r / rd
    return xd * s, yd * s


def project(p: Pose, u: float, v: float) -> Tuple[float, float]:
    """Pixel (u right, v down) -> (easting, northing) on the plane h metres below the camera.

    Ray in a nadir camera (forward, right, down) = (-y, x, 1); roll, then tilt, then heading."""
    x = (u - p.cx) / p.fx
    y = (v - p.cy) / p.fy
    x, y = _undistort(x, y, p.k1, p.k2, p.k3)
    r, t = math.radians(p.roll), math.radians(p.tilt)
    f0, r0, d0 = -y, x * math.cos(r) + math.sin(r), -x * math.sin(r) + math.cos(r)
    f, rt, d = f0 * math.cos(t) + d0 * math.sin(t), r0, -f0 * math.sin(t) + d0 * math.cos(t)
    if d <= 0:
        raise ValueError("ray points at or above the horizon; check tilt/roll")
    fm, rm = p.h * f / d, p.h * rt / d
    psi = math.radians(p.yaw)
    return (p.easting + fm * math.sin(psi) + rm * math.cos(psi),
            p.northing + fm * math.cos(psi) - rm * math.sin(psi))


def unproject(p: Pose, e: float, n: float) -> Tuple[float, float]:
    """(easting, northing) on the plane -> pixel (u, v). Inverse of project.

    Closed form when k1 = k2 = k3 = 0. Otherwise Newton on project (tol 1e-3 px).
    """
    u, v = _unproject_nodist(p, e, n)
    if p.k1 == 0.0 and p.k2 == 0.0 and p.k3 == 0.0:
        return u, v
    return _unproject_newton(p, e, n, u, v)


def _unproject_nodist(p: Pose, e: float, n: float) -> Tuple[float, float]:
    """Invert project ignoring distortion: ground point -> undistorted pixel."""
    de = e - p.easting
    dn = n - p.northing
    psi = math.radians(p.yaw)
    fm = de * math.sin(psi) + dn * math.cos(psi)
    rm = de * math.cos(psi) - dn * math.sin(psi)
    t = math.radians(p.tilt)
    r = math.radians(p.roll)
    # Undo heading (done above), then tilt, then roll. Scale is fixed by
    # the camera sitting h metres above the plane.
    f0 = fm * math.cos(t) - p.h * math.sin(t)
    d0 = fm * math.sin(t) + p.h * math.cos(t)
    r0 = rm
    scale = r0 * math.sin(r) + d0 * math.cos(r)
    if scale <= 0:
        raise ValueError("ray points at or above the horizon; check tilt/roll")
    x = (r0 * math.cos(r) - d0 * math.sin(r)) / scale
    y = -f0 / scale
    return x * p.fx + p.cx, y * p.fy + p.cy


def _unproject_newton(p: Pose, e: float, n: float, u: float, v: float,
                      tol: float = 1e-3, iters: int = 20) -> Tuple[float, float]:
    """Refine a pixel so project(p, u, v) hits (e, n). Stop when the step < tol px."""
    for _ in range(iters):
        pe, pn = project(p, u, v)
        re, rn = pe - e, pn - n
        eps = 1e-2
        pe_u, pn_u = project(p, u + eps, v)
        pe_v, pn_v = project(p, u, v + eps)
        j00 = (pe_u - pe) / eps
        j10 = (pn_u - pn) / eps
        j01 = (pe_v - pe) / eps
        j11 = (pn_v - pn) / eps
        det = j00 * j11 - j01 * j10
        if abs(det) < 1e-18:
            break
        du = (-re * j11 + rn * j01) / det
        dv = (re * j10 - rn * j00) / det
        u += du
        v += dv
        if math.hypot(du, dv) < tol:
            break
    return u, v
