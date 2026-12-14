"""Read a reviewer's saved grid labels back onto register entries.

The validation queue (marks_queue.json) links each blind thumbnail to the
entry it was cut from. The grid saves one class per judged thumbnail in a
classifications file; each becomes one row on that same entry_id. The class
rule is the grid's own: category_name when present, else the name of the
category_id among the file's categories that are not removed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from symsorter.marks.labels import map_label
from symsorter.marks.queue import QUEUE_CLASSES, QueueError
from symsorter.marks.schema import make_row, parse_time, validate_row
from symsorter.marks.sealed import (
    Seal, site_day_of_flight, site_day_of_stem)
from symsorter.marks.state import current_entries

SOURCE_KIND = "grid_label"
_NOT_COCO = "labels file is not a SymSorter classifications file"


@dataclass
class GridReport:
    built: int = 0
    not_judged: int = 0
    not_in_queue: int = 0
    entry_gone: int = 0
    image_mismatch: int = 0
    unknown_class: dict = field(default_factory=dict)


def _text(v):
    return str(v).strip() if v is not None else ""


def read_grid_labels(path):
    """({file_name: (class_name, time or None)}, reviewer id or None)."""
    try:
        coco = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise QueueError(_NOT_COCO) from None
    if not isinstance(coco, dict) or not isinstance(coco.get("images"), list) \
            or not isinstance(coco.get("annotations"), list) \
            or not isinstance(coco.get("categories"), list):
        raise QueueError(_NOT_COCO)
    cats = {}
    for c in coco["categories"]:
        if isinstance(c, dict) and not c.get("removed") and "id" in c:
            try:
                cats[int(c["id"])] = _text(c.get("name"))
            except (TypeError, ValueError):
                continue
    file_of = {}
    for img in coco["images"]:
        if isinstance(img, dict) and "id" in img and "file_name" in img:
            try:
                file_of[img["id"]] = str(img["file_name"])
            except TypeError:
                continue
    out = {}
    for ann in coco["annotations"]:
        if not isinstance(ann, dict):
            continue
        try:
            name = _text(ann.get("category_name"))
            if not name:
                name = cats.get(int(ann["category_id"]), "")
            fname = file_of.get(ann.get("image_id"))
        except (TypeError, ValueError, KeyError):
            continue
        if not name or fname is None:
            continue
        out[fname] = (name, _text(ann.get("time")) or None)
    rev = coco.get("reviewer")
    rid = _text(rev.get("id")) if isinstance(rev, dict) else ""
    return out, (rid or None)


def _row_time(text, now):
    if text is not None:
        try:
            parse_time(text)
            return text, False
        except (ValueError, TypeError):
            pass
    return now, True


def _latest_answers(rows, reviewer):
    """({entry_id: latest source_label}, {(entry_id, source_label, time)})."""
    best = {}
    seen = set()
    for pos, r in enumerate(rows):
        if r.get("retracted") or r["by"] != reviewer \
                or r["source"].get("kind") != SOURCE_KIND:
            continue
        key = (parse_time(r["time"]), pos)
        seen.add((r["entry_id"], r.get("source_label"), key[0]))
        if r["entry_id"] not in best or key > best[r["entry_id"]][0]:
            best[r["entry_id"]] = (key, r.get("source_label"))
    return {k: v[1] for k, v in best.items()}, seen


def grid_label_rows(flight, labels, table, reviewer, existing_rows, now,
                    seal: Seal):
    """(rows, report): a row per judged thumbnail whose answer changed.

    built counts the answers read; only those that differ from the
    reviewer's latest grid_label answer on the entry become rows.
    """
    seal.refuse(flight)
    report = GridReport()
    want = site_day_of_flight(flight)
    entries = {e.entry_id: e for e in current_entries(existing_rows)}
    latest, seen = _latest_answers(existing_rows, reviewer)
    in_table = {item["file"] for item in table["items"]}
    rows = []
    for item in table["items"]:
        image = item["image"]
        if seal.is_sealed_stem(image) or site_day_of_stem(image) != want:
            continue
        found = labels.get(item["file"])
        if found is None:
            report.not_judged += 1
            continue
        cls, time_text = found
        if cls not in QUEUE_CLASSES:
            report.unknown_class[cls] = report.unknown_class.get(cls, 0) + 1
            continue
        entry = entries.get(item["entry_id"])
        if entry is None:
            report.entry_gone += 1
            continue
        if entry.image.casefold() != image.casefold():
            report.image_mismatch += 1
            continue
        report.built += 1
        if latest.get(entry.entry_id) == cls:
            continue  # same answer as this reviewer's latest: nothing new
        time, is_import = _row_time(time_text, now)
        if not is_import and (
                entry.entry_id, cls, parse_time(time)) in seen:
            continue  # this very answer is already in the register
        if cls == "unsure":
            label, view, fp, certainty = (
                entry.label, entry.view, entry.false_positive, "unsure")
        else:
            label, view, fp = map_label(cls)
            certainty = "checked"
        row = make_row(
            survey=flight, image=entry.image, shape=entry.shape,
            points=[list(p) for p in entry.points], label=label, view=view,
            false_positive=fp, certainty=certainty, by=reviewer,
            source_kind=SOURCE_KIND,
            source_ref="%s/%s" % (reviewer, entry.entry_id), time=time,
            time_is_import=is_import, entry_id=entry.entry_id,
            source_label=cls)
        validate_row(row)
        rows.append(row)
    report.not_in_queue = len(set(labels) - in_table)
    return rows, report
