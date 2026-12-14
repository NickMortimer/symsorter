"""Validation queue: blind review thumbnails for register entries.

A thumbnail is 224 x 224 px at native resolution, always centred on the
entry's centre, with nothing drawn on it. Neither the file names nor the id
table carry a label, view, certainty, source or author.
"""
from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from symsorter.clip_encode import save_folder_embeddings
from symsorter.outline.frames import IMAGE_EXTS
from symsorter.outline.review_folder import CROP_SIZE

from .matching import centre_of
from .sealed import Seal, site_day_of_flight, site_day_of_stem
from .state import Entry, current_entries

QUEUE_SCHEMA = "symsorter.marks_queue/1"
TABLE_NAME = "marks_queue.json"
NPZ_NAME = "encoding_dinov3_000.npz"
CLASSES_NAME = "classes.yaml"
REVIEW_NAME = "review.json"
QUEUE_CLASSES = (
    "turtle_surface", "turtle_just_below", "turtle_deep", "unsure",
    "not_of_interest", "waves", "ocean", "benthic", "beach", "boat", "ray",
    "shark", "dugong", "dolphin", "human", "fish_school")
CHUNK = 512


class QueueError(ValueError):
    """A validation queue problem with a plain message."""


@dataclass
class QueueReport:
    queued: int = 0
    already_judged: int = 0
    no_image: int = 0
    unreadable_image: int = 0
    not_this_survey: int = 0
    wider_than_thumb: int = 0


def _judged_ids(rows, reviewer):
    """Entry ids with a live row by the reviewer after the last retraction.

    Position rows are derived, not judgments: they never count as a review.
    """
    from .schema import is_position_row
    by_entry = {}
    for r in rows:
        if is_position_row(r):
            continue
        by_entry.setdefault(r["entry_id"], []).append(r)
    from .state import _key
    done = set()
    for eid, group in by_entry.items():
        live = []
        for r in sorted(group, key=_key):
            if r.get("retracted"):
                live = []
            else:
                live.append(r)
        if any(r["by"] == reviewer for r in live):
            done.add(eid)
    return done


def entries_to_judge(rows, reviewer):
    """(current entries the reviewer has not judged, number already judged)."""
    done = _judged_ids(rows, reviewer)
    entries = current_entries(rows)
    todo = [e for e in entries if e.entry_id not in done]
    return todo, len(entries) - len(todo)


def thumb_rect(cx, cy):
    left = round(cx - CROP_SIZE / 2)
    top = round(cy - CROP_SIZE / 2)
    return (left, top, left + CROP_SIZE, top + CROP_SIZE)


def _index_pictures(survey_dir):
    index = {}
    for p in sorted(Path(survey_dir).iterdir()):
        if p.name.startswith("._") or p.suffix.lower() not in IMAGE_EXTS:
            continue
        if p.is_file():
            index.setdefault(p.stem.casefold(), p)
    return index


def _wider(e):
    b = e.bbox
    return b is not None and (b[2] - b[0] > CROP_SIZE or b[3] - b[1] > CROP_SIZE)


def _write_table(out, flight, reviewer, now, items):
    table = {"schema": QUEUE_SCHEMA, "survey": flight, "reviewer": reviewer,
             "created": now, "items": items}
    tmp = out / (TABLE_NAME + ".tmp")
    tmp.write_text(json.dumps(table, indent=1), encoding="utf-8")
    os.replace(tmp, out / TABLE_NAME)


def build_queue(survey_dir, flight, rows, reviewer, out, seal, encoder, now,
                rng):
    survey_dir, out = Path(survey_dir), Path(out)
    todo, judged = entries_to_judge(rows, reviewer)
    report = QueueReport(already_judged=judged)
    rng.shuffle(todo)
    want = site_day_of_flight(flight)
    index = _index_pictures(survey_dir) if todo else {}
    names, items = set(), []
    for e in todo:
        if seal.is_sealed_stem(e.image) or site_day_of_stem(e.image) != want:
            report.not_this_survey += 1
            continue
        path = index.get(e.image.casefold())
        if path is None:
            report.no_image += 1
            continue
        cx, cy = centre_of(e.shape, e.points, e.bbox)
        rect = thumb_rect(cx, cy)
        try:
            with Image.open(path) as im:
                cut = im.convert("RGB").crop(rect)
                # Brand-new image: nothing (EXIF, XMP, comment, ICC) is
                # inherited from the source photo.
                thumb = Image.new("RGB", cut.size)
                thumb.paste(cut)
        except Exception:
            report.unreadable_image += 1
            continue
        out.mkdir(parents=True, exist_ok=True)
        while True:
            name = "q_%010x.jpg" % rng.getrandbits(40)
            if name not in names:
                break
        names.add(name)
        thumb.save(out / name, "JPEG", quality=95, subsampling=0)
        if _wider(e):
            report.wider_than_thumb += 1
        items.append({"file": name, "entry_id": e.entry_id, "image": e.image,
                      "crop_left_top": [rect[0], rect[1]]})
    report.queued = len(items)
    if not items:
        return report

    vectors = {}
    for i in range(0, len(items), CHUNK):
        chunk = items[i:i + CHUNK]
        images = []
        for it in chunk:
            with Image.open(out / it["file"]) as im:
                images.append(im.convert("RGB"))
        vecs = encoder(images)
        for it, v in zip(chunk, vecs):
            vectors[it["file"]] = v
    save_folder_embeddings(
        out / NPZ_NAME, vectors, {n: (CROP_SIZE, CROP_SIZE) for n in vectors},
        crop_size=0, model_type="dinov3")
    classes = ["classes:"]
    for i, c in enumerate(QUEUE_CLASSES):
        classes.append("- name: %s\n  class_id: %d" % (c, i + 1))
    (out / CLASSES_NAME).write_text("\n".join(classes) + "\n", encoding="utf-8")
    (out / REVIEW_NAME).write_text(
        json.dumps({"reviewer_id": reviewer}), encoding="utf-8")
    _write_table(out, flight, reviewer, now, items)
    return report


def read_queue(folder):
    path = Path(folder) / TABLE_NAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise QueueError("cannot read %s" % TABLE_NAME) from None
    if not isinstance(data, dict) or data.get("schema") != QUEUE_SCHEMA \
            or not isinstance(data.get("items"), list):
        raise QueueError("%s is not a validation queue" % TABLE_NAME)
    files, ids = set(), set()
    for it in data["items"]:
        if not isinstance(it, dict) or not all(
                isinstance(it.get(k), str) for k in ("file", "entry_id", "image")):
            raise QueueError("%s is not a validation queue" % TABLE_NAME)
        if it["file"] in files or it["entry_id"] in ids:
            raise QueueError("%s is not a validation queue" % TABLE_NAME)
        files.add(it["file"])
        ids.add(it["entry_id"])
    return data
