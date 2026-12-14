"""Same-spot rule and joining for the marks register.

All positions are original picture pixels. Pure geometry, no I/O.
"""
from __future__ import annotations

import math

MATCH_RULE = "centre-in-box/1"
POINT_MERGE_PX = None  # set in Task 10


def _centre(shape, points, bbox):
    if shape == "point":
        return (points[0][0], points[0][1])
    return ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)


def _inside(c, bbox):
    return bbox[0] <= c[0] <= bbox[2] and bbox[1] <= c[1] <= bbox[3]


def same_spot(shape, points, bbox, entry, point_merge_px):
    """True when the mark (shape, points, bbox) is the same spot as entry."""
    ca = _centre(shape, points, bbox)
    cb = _centre(entry.shape, entry.points, entry.bbox)
    if shape == "point" and entry.shape == "point":
        if point_merge_px is None:
            return False
        return math.hypot(ca[0] - cb[0], ca[1] - cb[1]) <= point_merge_px
    if shape == "point":
        return _inside(ca, entry.bbox)
    if entry.shape == "point":
        return _inside(cb, bbox)
    return _inside(ca, entry.bbox) or _inside(cb, bbox)


def join_target(shape, points, bbox, image, entries, point_merge_px):
    """Pick the entry a new mark joins: (entry_id or None, ambiguous)."""
    cands = [e for e in entries
             if e.image == image
             and same_spot(shape, points, bbox, e, point_merge_px)]
    if not cands:
        return (None, False)
    if len(cands) == 1:
        return (cands[0].entry_id, False)
    for i, a in enumerate(cands):
        for b in cands[i + 1:]:
            if not same_spot(a.shape, a.points, a.bbox, b, point_merge_px):
                return (None, True)
    c = _centre(shape, points, bbox)

    def dist(e):
        ec = _centre(e.shape, e.points, e.bbox)
        return (math.hypot(c[0] - ec[0], c[1] - ec[1]), e.entry_id)

    return (min(cands, key=dist).entry_id, False)
