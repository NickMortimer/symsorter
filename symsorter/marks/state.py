"""Current state of each entry in a marks register, from its rows.

Pure and order-independent: rows are ordered by (time, row_id) internally.
Position rows (source kind "position") are derived, not judgments: they are
set aside before the call is worked out and only supply Entry.position.
"""
from __future__ import annotations

from dataclasses import dataclass

from symsorter.blind.reviewers import ID_RE

from .schema import CERTAINTY_RANK, SHAPE_RANK, is_position_row, parse_time


@dataclass(frozen=True)
class Entry:
    """Current state of one entry.

    `position` is the position of the entry's latest position row (highest
    pose_version), or None when it has none or it was withdrawn. It may be
    stale: a caller who needs a CURRENT position must use
    state.current_position(entry, latest_poses(pose table)).
    """
    entry_id: str
    image: str
    label: str
    view: object
    false_positive: bool
    certainty: str
    conflict: bool
    by: str
    shape: str
    points: list
    bbox: object
    area_px: object
    bbox_area_px: object
    group_id: object
    n_rows: int
    source_label: object = None
    position: object = None  # see the class docstring: may be stale


def _key(row):
    return (parse_time(row["time"]), row["row_id"])


def _resolve(rows):
    """Return an Entry for one entry's rows, or None if retracted."""
    split = _split(rows)
    if split is None:
        return None
    counted, positions = split
    pos = {id(r): i for i, r in enumerate(counted)}

    call = max(counted, key=lambda r: (CERTAINTY_RANK[r["certainty"]], pos[id(r)]))
    shape = max(counted, key=lambda r: (SHAPE_RANK[r["shape"]], pos[id(r)]))

    certainty = call["certainty"]
    conflict = False
    if not any(r["certainty"] == "settled" for r in counted):
        latest_by = {}
        for r in counted:  # ascending, so later rows overwrite
            if CERTAINTY_RANK[r["certainty"]] == 2:
                latest_by[r["by"]] = r
        calls = {(r["label"], bool(r["false_positive"])) for r in latest_by.values()}
        if len(latest_by) > 1 and len(calls) > 1:
            conflict = True
            certainty = "unsure"
        else:
            groups = {}
            for r in latest_by.values():
                if r["certainty"] == "checked" and ID_RE.match(r["by"]):
                    k = (r["label"], r.get("view"), bool(r["false_positive"]))
                    groups.setdefault(k, []).append(r)
            agreeing = [r for g in groups.values() if len(g) >= 2 for r in g]
            if agreeing:
                call = max(agreeing, key=lambda r: pos[id(r)])
                certainty = "settled"

    group_id = next((r["group_id"] for r in counted if r.get("group_id") is not None), None)
    return Entry(
        entry_id=call["entry_id"], image=call["image"], label=call["label"],
        view=call.get("view"), false_positive=call["false_positive"],
        certainty=certainty, conflict=conflict, by=call["by"],
        shape=shape["shape"], points=shape["points"], bbox=shape["bbox"],
        area_px=shape["area_px"], bbox_area_px=shape["bbox_area_px"],
        group_id=group_id, n_rows=len(rows),
        source_label=call.get("source_label"),
        position=_latest_position(positions))


def _split(rows):
    """(judgment rows after the last retraction, position rows after it), or None if retracted.

    Position rows are set aside first: they never retract or revive an entry.
    """
    ordered = sorted(rows, key=_key)
    positions = [r for r in ordered if is_position_row(r)]
    ordered = [r for r in ordered if not is_position_row(r)]
    if not ordered or ordered[-1].get("retracted"):
        return None
    last_retraction = -1
    for i, r in enumerate(ordered):
        if r.get("retracted"):
            last_retraction = i
    counted = ordered[last_retraction + 1:]
    if last_retraction >= 0:
        cut = _key(ordered[last_retraction])
        positions = [r for r in positions if _key(r) > cut]
    return counted, positions


def _latest_position_row(position_rows):
    """The row behind Entry.position, or None (none, or withdrawn)."""
    if not position_rows:
        return None
    best = max(position_rows, key=lambda r: (
        r["position"]["pose_version"], _key(r)))
    if best["position"].get("withdrawn"):
        return None
    return best


def _latest_position(position_rows):
    best = _latest_position_row(position_rows)
    return None if best is None else best["position"]


def latest_position_rows(rows):
    """entry_id -> the register row that supplied Entry.position, for current entries that have one."""
    groups = {}
    for r in rows:
        groups.setdefault(r["entry_id"], []).append(r)
    out = {}
    for eid, group in groups.items():
        split = _split(group)
        if split is None:
            continue
        best = _latest_position_row(split[1])
        if best is not None:
            out[eid] = best
    return out


def current_position(entry, poses):
    """entry.position if it was computed from the photo's latest live pose, else None.

    `poses` is pose_table.latest_poses(...): case-folded image stem -> row.
    A position from an older pose version (or for a photo now without a
    pose) is stale and reads as None here.
    """
    pos = entry.position
    pose = poses.get(str(entry.image).casefold())
    if pos is None or pose is None or pos["pose_version"] != pose["pose_version"]:
        return None
    return pos


def current_entries(rows):
    """Current state of every non-retracted entry, sorted by (image, entry_id)."""
    groups = {}
    for r in rows:
        groups.setdefault(r["entry_id"], []).append(r)
    out = [e for e in (_resolve(g) for g in groups.values()) if e is not None]
    out.sort(key=lambda e: (e.image, e.entry_id))
    return out
