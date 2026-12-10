"""Ground cells, the frame that looks at each one, and the animals on them.

A cell is a square of the survey grid. It is covered when some frame sees the
whole square with the slice margin still inside the image. The look is the
most nadir of those frames. Turtle marks in one flight cluster into animals.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from symsorter.blind.marks import TURTLE_LABELS, Mark
from symsorter.review.pose import Pose, project, unproject

SLICE_PX = 624
MARGIN_PX = 64
WINDOW_PX = SLICE_PX + 2 * MARGIN_PX  # 752


@dataclass(frozen=True)
class Look:
    """One covered cell as seen in a frame. `u`, `v` is the cell-centre pixel."""

    frame: str
    u: float
    v: float

    def window(self) -> Tuple[int, int]:
        """Top-left of the 752 px slice centred on the rounded centre pixel."""
        half = WINDOW_PX // 2  # 376
        return (round(self.u) - half, round(self.v) - half)


@dataclass(frozen=True)
class Animal:
    aid: str
    marks: Tuple[Mark, ...]
    x: float
    y: float
    cell: Tuple[int, int]
    split: bool


def cell_side(poses: Dict[str, Pose]) -> float:
    """Ground size of 624 px at the survey's median nadir GSD, h / fx."""
    gsds = [pose.h / pose.fx for pose in poses.values()]
    return SLICE_PX * float(np.median(gsds))


def build_cells(
    poses: Dict[str, Pose],
    wh: Dict[str, Tuple[int, int]],
    side: float,
) -> Tuple[Dict[Tuple[int, int], Look], int]:
    """Covered cells → look, and how many cells are seen but not covered.

    Cell (i, j) is the half-open square [i·side, (i+1)·side) × [j·side, (j+1)·side).
    A frame covers it when the 752 window about the centre pixel lies inside
    the image and all four corners fall at least 64 px inside the image.
    The look is the covering frame whose centre pixel is closest to the image
    centre. Ties take the earliest frame, then the stem.
    An uncovered cell has its centre inside at least one footprint.
    """
    best: Dict[Tuple[int, int], Tuple[Tuple[float, float, str], float, float]] = {}
    seen: Set[Tuple[int, int]] = set()
    for stem, pose in poses.items():
        width, height = wh[stem]
        bounds = _footprint_bounds(pose, width, height, pad=side)
        if bounds is None:
            continue
        e0, e1, n0, n1 = bounds
        i0, i1 = math.floor(e0 / side), math.floor(e1 / side)
        j0, j1 = math.floor(n0 / side), math.floor(n1 / side)
        for i in range(i0, i1 + 1):
            for j in range(j0, j1 + 1):
                centre = _pixel(pose, (i + 0.5) * side, (j + 0.5) * side)
                if centre is None:
                    continue
                u, v = centre
                if not (0.0 <= u < width and 0.0 <= v < height):
                    continue
                seen.add((i, j))
                if not _window_inside(u, v, width, height):
                    continue
                if not _corners_spared(pose, width, height, i, j, side):
                    continue
                dist = math.hypot(u - width / 2.0, v - height / 2.0)
                rank = (dist, pose.time, stem)
                prev = best.get((i, j))
                if prev is None or rank < prev[0]:
                    best[(i, j)] = (rank, u, v)

    covered = {
        cell: Look(rank[2], u, v)
        for cell, (rank, u, v) in best.items()
    }
    return covered, len(seen - covered.keys())


def cluster_animals(
    marks: Sequence[Mark],
    poses: Dict[str, Pose],
    flight_of: Dict[str, int],
    side: float,
) -> List[Animal]:
    """Turtle marks, single-linkage at side/2 within one flight, one animal each.

    Position is the coordinate-wise median. `split` is set when the marks'
    ground points fall in more than one cell. Other labels are ignored.
    `aid` is the cluster's mark ids joined in mark_id order.
    """
    by_flight: Dict[int, List[Tuple[Mark, float, float]]] = {}
    for mark in marks:
        if mark.label not in TURTLE_LABELS:
            continue
        pose = poses.get(mark.frame)
        if pose is None or mark.frame not in flight_of:
            continue
        ground = _pixel_ground(pose, mark.u, mark.v)
        if ground is None:
            continue
        by_flight.setdefault(flight_of[mark.frame], []).append((mark, *ground))

    animals: List[Animal] = []
    for items in by_flight.values():
        points = np.array([(east, north) for _mark, east, north in items], dtype=np.float64)
        labels = _cluster_labels(points, side / 2.0)
        groups: Dict[int, List[int]] = {}
        for index, label in enumerate(labels):
            groups.setdefault(int(label), []).append(index)
        for indexes in groups.values():
            chosen = tuple(sorted((items[i][0] for i in indexes), key=lambda m: m.mark_id))
            xs = [items[i][1] for i in indexes]
            ys = [items[i][2] for i in indexes]
            x = float(np.median(xs))
            y = float(np.median(ys))
            cells = {
                (math.floor(px / side), math.floor(py / side))
                for px, py in zip(xs, ys)
            }
            animals.append(Animal(
                aid="+".join(mark.mark_id for mark in chosen),
                marks=chosen,
                x=x,
                y=y,
                cell=(math.floor(x / side), math.floor(y / side)),
                split=len(cells) > 1,
            ))
    animals.sort(key=lambda animal: (animal.x, animal.y, animal.aid))
    return animals


def strata(
    covered: Set[Tuple[int, int]],
    excluded: Set[Tuple[int, int]],
    turtle_cells: Set[Tuple[int, int]],
) -> Dict[Tuple[int, int], str]:
    """M turtle cells (kept even if excluded), N their covered neighbours, R the rest.

    N and R are covered cells that are not excluded. A neighbour shares an
    edge or a corner with an M cell. Excluded non-turtle cells are omitted.
    """
    covered_set = set(covered)
    excluded_set = set(excluded)
    m_cells = covered_set & set(turtle_cells)
    neighbours: Set[Tuple[int, int]] = set()
    for i, j in m_cells:
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                neighbours.add((i + di, j + dj))
    out: Dict[Tuple[int, int], str] = {}
    for cell in covered_set:
        if cell in m_cells:
            out[cell] = "M"
        elif cell in excluded_set:
            continue
        elif cell in neighbours:
            out[cell] = "N"
        else:
            out[cell] = "R"
    return out


def predictor(look: Look, dets: Sequence[Sequence[float]]) -> float:
    """Max detection score whose box centre lies in the slice window, else 0.

    The window is half-open: [x0, x0+752) × [y0, y0+752).
    """
    x0, y0 = look.window()
    x1 = x0 + WINDOW_PX
    y1 = y0 + WINDOW_PX
    best: Optional[float] = None
    for box in dets:
        cx = (box[0] + box[2]) / 2.0
        cy = (box[1] + box[3]) / 2.0
        if x0 <= cx < x1 and y0 <= cy < y1:
            score = float(box[4])
            if best is None or score > best:
                best = score
    return 0.0 if best is None else best


def _pixel(pose: Pose, east: float, north: float) -> Optional[Tuple[float, float]]:
    try:
        return unproject(pose, east, north)
    except ValueError:
        return None


def _pixel_ground(pose: Pose, u: float, v: float) -> Optional[Tuple[float, float]]:
    try:
        return project(pose, u, v)
    except ValueError:
        return None


def _window_inside(u: float, v: float, width: int, height: int) -> bool:
    x0 = round(u) - WINDOW_PX // 2
    y0 = round(v) - WINDOW_PX // 2
    return x0 >= 0 and y0 >= 0 and x0 + WINDOW_PX <= width and y0 + WINDOW_PX <= height


def _corners_spared(pose: Pose, width: int, height: int, i: int, j: int, side: float) -> bool:
    for east, north in (
        (i * side, j * side),
        ((i + 1) * side, j * side),
        (i * side, (j + 1) * side),
        ((i + 1) * side, (j + 1) * side),
    ):
        pix = _pixel(pose, east, north)
        if pix is None:
            return False
        u, v = pix
        if u < MARGIN_PX or v < MARGIN_PX or u > width - MARGIN_PX or v > height - MARGIN_PX:
            return False
    return True


def _footprint_bounds(
    pose: Pose, width: int, height: int, pad: float,
) -> Optional[Tuple[float, float, float, float]]:
    """Ground bbox of the image rectangle, expanded by `pad` metres."""
    pts = []
    for u, v in ((0.0, 0.0), (float(width), 0.0), (float(width), float(height)), (0.0, float(height))):
        try:
            pts.append(project(pose, u, v))
        except ValueError:
            continue
    if not pts:
        return None
    east = [p[0] for p in pts]
    north = [p[1] for p in pts]
    return min(east) - pad, max(east) + pad, min(north) - pad, max(north) + pad


def _cluster_labels(points: np.ndarray, thresh: float) -> np.ndarray:
    if len(points) == 1:
        return np.ones(1, dtype=int)
    linked = linkage(points, method="single")
    return fcluster(linked, t=thresh, criterion="distance")
