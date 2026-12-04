"""Group repeat sightings of one animal across overlapping drone photos.

Ported from the grouping-drone-sightings skill (photo_table, link_line). Looks are linked photo to
photo inside a flight line with a one-to-one (Hungarian) assignment on ground distance, so two looks
from one photo never share a group. Line numbers are global (unique across the dataset).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from symsorter.review.pose import Pose

FLIGHT_GAP_S = 60.0
LINE_GAP_S = 8.0


@dataclass(frozen=True)
class Look:
    id: str
    stem: str
    e: float
    n: float
    score: float


def _track_axis(step: np.ndarray) -> float:
    """Direction-free axis of the steps (radians clockwise from north): the axial mean
    0.5*atan2(sum sin 2t, sum cos 2t), so headings near 0 and near 180 agree. Zero steps
    (hovering) carry no heading and are left out."""
    moved = np.hypot(step[:, 0], step[:, 1]) > 0
    if not moved.any():
        return 0.0
    th = np.arctan2(step[moved, 0], step[moved, 1])
    return 0.5 * float(np.arctan2(np.sin(2 * th).sum(), np.cos(2 * th).sum()))


def _reversals(d: np.ndarray, turn: np.ndarray) -> np.ndarray:
    """Per step, True where the along-track sign flips against the last moving step of the same
    line. A zero step (hover) is not a reversal; a line break (turn) starts afresh."""
    rev = np.zeros(len(d), bool)
    prev = 0.0
    for i in range(len(d)):
        if turn[i]:
            prev = 0.0
        elif d[i] != 0:
            rev[i] = prev != 0 and d[i] != prev
            prev = d[i]
    return rev


def flight_lines(poses: Dict[str, Pose]) -> Dict[str, Tuple[int, int, int]]:
    """stem -> (flight, line, photo_no). Photos ordered by (time, stem); a new flight starts after a
    gap > 60 s; a new line at a time gap > 8 s, a reversal of direction, or a mostly sideways step."""
    ph = sorted(poses.values(), key=lambda p: (p.time, p.stem))
    out: Dict[str, Tuple[int, int, int]] = {}
    flight, start, line_off, photo_no = 0, 0, 0, 0
    groups: List[List[Pose]] = []
    for i, p in enumerate(ph):
        if i and p.time - ph[i - 1].time > FLIGHT_GAP_S:
            groups.append(ph[start:i]); start = i
    groups.append(ph[start:])
    for flight, g in enumerate(groups):
        if not g:
            continue
        brk = np.zeros(len(g), int)
        if len(g) >= 2:
            c = np.array([[p.easting, p.northing] for p in g], float)
            dt = np.diff([p.time for p in g])
            step = np.diff(c, axis=0)                                  # photo i-1 -> i
            ax = _track_axis(step)
            along = step @ np.array([np.sin(ax), np.cos(ax)])
            side = np.abs(step @ np.array([np.cos(ax), -np.sin(ax)]))
            turn = (dt > LINE_GAP_S) | (side > np.abs(along))
            brk[1:] = turn | _reversals(np.sign(along), turn)
        line = np.cumsum(brk)
        for p, ln in zip(g, line):
            out[p.stem] = (flight, line_off + int(ln), photo_no)
            photo_no += 1
        line_off += int(line[-1]) + 1
    return out


def _link_line(xy_by_photo: List[np.ndarray], photo_nos: Sequence[int], gate: float,
               max_gap: int) -> List[np.ndarray]:
    """Per photo with looks (in photo order) an (n, 2) array of positions -> track id of each
    look. ``photo_nos`` are the photos' real numbers, so photos without looks count as misses:
    a track stays live for at most ``max_gap`` missed photos."""
    next_id, tracks, out = 0, {}, []        # id -> (last xy, photo number last seen)
    for p, xy in zip(photo_nos, xy_by_photo):
        ids = np.full(len(xy), -1)
        live = [k for k, (_, last) in tracks.items() if p - last <= max_gap + 1]
        if live and len(xy):
            last_xy = np.array([tracks[k][0] for k in live])
            cost = np.linalg.norm(xy[:, None, :] - last_xy[None, :, :], axis=2)
            r, c = linear_sum_assignment(np.where(cost <= gate, cost, 1e6))
            for i, j in zip(r, c):
                if cost[i, j] <= gate:
                    ids[i] = live[j]
        for i in range(len(xy)):
            if ids[i] < 0:
                ids[i] = next_id; next_id += 1
            tracks[ids[i]] = (xy[i], p)
        out.append(ids)
    return out


def group_looks(looks: Sequence[Look], lines: Dict[str, Tuple[int, int, int]],
                gate: float = 4.0, max_gap: int = 1) -> Dict[str, str]:
    """look id -> "<flight>/<line>#<n>". Looks whose photo is not in `lines` get their own group."""
    out: Dict[str, str] = {}
    by_line: Dict[Tuple[int, int], Dict[int, List[Look]]] = {}
    for lk in looks:
        if lk.stem not in lines:
            out[lk.id] = f"none/{lk.id}#0"
            continue
        f, ln, no = lines[lk.stem]
        by_line.setdefault((f, ln), {}).setdefault(no, []).append(lk)
    for (f, ln), photos in by_line.items():
        order = sorted(photos)
        parts = [photos[no] for no in order]
        ids = _link_line([np.array([[q.e, q.n] for q in part], float) for part in parts], order,
                         gate, max_gap)
        for part, tid in zip(parts, ids):
            for q, t in zip(part, tid):
                out[q.id] = f"{f}/{ln}#{int(t)}"
    return out
