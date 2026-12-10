"""Synthetic nadir survey for the blind-slice tests.

Cameras look straight down. Frame (line, k) sits at

    east  = line * (1 - overlap) * WIDTH * h / FX
    north = k    * (1 - overlap) * HEIGHT * h / FY

so `overlap` is the fractional overlap of neighbouring footprints. The image
is WIDTH × HEIGHT with focal lengths FX = FY and the principal point at the
image centre. No real survey data.
"""
from __future__ import annotations

from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

from symsorter.blind.marks import Mark
from symsorter.review.pose import Pose, unproject

WIDTH = 2000
HEIGHT = 1500
FX = 2000.0
FY = 2000.0


class Survey(NamedTuple):
    poses: Dict[str, Pose]
    wh: Dict[str, Tuple[int, int]]
    marks: List[Mark]
    dets: Dict[str, List[List[float]]]


def separated_turtles(
    h: float = 60, overlap: float = 0.7,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Two ground points, each inside three frames of a different line.

    For overlap 0.7 the along-track step is 0.3 of the footprint, so a point
    on frame k's nadir is also inside frames k-1 and k+1 only. Each point is
    offset toward the outer edge of its line, past the neighbouring line's
    footprint. The two points are several cell-sides apart.
    """
    gsd_x = h / FX
    gsd_y = h / FY
    half_w = WIDTH * gsd_x / 2.0
    step_e = (1.0 - overlap) * WIDTH * gsd_x
    step_n = (1.0 - overlap) * HEIGHT * gsd_y
    north = 2.0 * step_n
    east_a = -0.6 * half_w
    east_b = 2.0 * step_e + 0.6 * half_w
    return (east_a, north), (east_b, north)


def make_survey(
    n_lines: int = 3,
    frames_per_line: int = 8,
    h: float = 60,
    overlap: float = 0.7,
    turtles: Optional[Sequence[Tuple[float, float]]] = None,
) -> Survey:
    """Poses, image sizes, turtle marks rendered with unproject, and dets.

    `turtles` are ground (easting, northing) points. Each point becomes a
    `turtle_surface` mark on every frame whose image contains it, and a
    detection box centred on that mark. `dets` is keyed by frame stem.
    """
    gsd_x = float(h) / FX
    gsd_y = float(h) / FY
    step_e = (1.0 - overlap) * WIDTH * gsd_x
    step_n = (1.0 - overlap) * HEIGHT * gsd_y
    cx = WIDTH / 2.0
    cy = HEIGHT / 2.0
    poses: Dict[str, Pose] = {}
    wh: Dict[str, Tuple[int, int]] = {}
    for line in range(n_lines):
        for k in range(frames_per_line):
            stem = f"L{line:02d}F{k:02d}"
            poses[stem] = Pose(
                stem,
                easting=line * step_e,
                northing=k * step_n,
                h=float(h),
                yaw=0.0,
                tilt=0.0,
                roll=0.0,
                fx=FX,
                fy=FY,
                cx=cx,
                cy=cy,
                k1=0.0,
                k2=0.0,
                k3=0.0,
                time=float(line * frames_per_line + k),
            )
            wh[stem] = (WIDTH, HEIGHT)

    marks: List[Mark] = []
    dets: Dict[str, List[List[float]]] = {stem: [] for stem in poses}
    for east, north in turtles or ():
        for stem, pose in poses.items():
            try:
                u, v = unproject(pose, float(east), float(north))
            except ValueError:
                continue
            if not (0.0 <= u < WIDTH and 0.0 <= v < HEIGHT):
                continue
            marks.append(Mark(
                stem, "turtle_surface", float(u), float(v),
                f"{stem}#{len(dets[stem])}",
            ))
            half = 8.0
            dets[stem].append([u - half, v - half, u + half, v + half, 0.5])
    return Survey(poses, wh, marks, dets)
