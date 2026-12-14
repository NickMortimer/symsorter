"""Same-spot rule and joining for the marks register.

All positions are original picture pixels. Pure geometry, no I/O.
"""
from __future__ import annotations

import math

MATCH_RULE = "centre-in-box/1"
# Two point marks in one image closer than this are one spot. Measured on
# LAKE_20230502T1441: closest pair 25.6 px, 1st percentile 35.2 px (probe doc).
POINT_MERGE_PX = 17


def centre_of(shape, points, bbox):
    if shape == "point":
        return (points[0][0], points[0][1])
    return ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)


_centre = centre_of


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


def stem_key(name):
    """Case-folded file stem: directory (/ or backslash) and extension removed."""
    base = str(name).replace("\\", "/").split("/")[-1]
    dot = base.rfind(".")
    if dot > 0:
        base = base[:dot]
    return base.casefold()


def sort_detections(dets, entries, point_merge_px):
    """Sort detections against current entries.

    dets: (image_stem, [x1, y1, x2, y2], score[, tag]). Returns {"known", "new",
    "missed"}. A detection is known once, against the nearest matching entry
    (ties: smaller entry_id); every entry any detection matched counts as found.
    """
    by_image = {}
    for e in entries:
        by_image.setdefault(stem_key(e.image), []).append(e)
    found = set()
    known = []
    new = []
    for det in dets:
        image, box, score = det[:3]
        tag = det[3:]  # optional caller tag, passed through as "tag"
        x1, y1, x2, y2 = box
        pts = [[x1, y1], [x2, y2]]
        cands = [e for e in by_image.get(stem_key(image), [])
                 if same_spot("box", pts, [x1, y1, x2, y2], e, point_merge_px)]
        box_out = [x1, y1, x2, y2]
        if not cands:
            item = {"image": image, "box": box_out, "score": score}
            if tag:
                item["tag"] = tag[0]
            new.append(item)
            continue
        for e in cands:
            found.add(e.entry_id)
        c = _centre("box", pts, box_out)

        def dist(e):
            ec = _centre(e.shape, e.points, e.bbox)
            return (math.hypot(c[0] - ec[0], c[1] - ec[1]), e.entry_id)

        best = min(cands, key=dist)
        item = {
            "image": best.image,
            "box": box_out, "score": score,
            "entry_id": best.entry_id, "label": best.label, "view": best.view,
            "false_positive": best.false_positive, "certainty": best.certainty}
        if tag:
            item["tag"] = tag[0]
        known.append(item)
    missed = [
        {"image": e.image, "entry_id": e.entry_id, "view": e.view,
         "certainty": e.certainty, "shape": e.shape, "points": e.points}
        for e in entries
        if e.label == "turtle" and not e.false_positive
        and e.entry_id not in found]
    return {"known": known, "new": new, "missed": missed}
