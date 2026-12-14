"""Read thumbnails the original observer sorted into class folders.

Turtle thumbnails come from a CSV holding their frame box. Other classes come
from a walk of the sorted folders, with a BoxLookup supplying each frame box.
Sealed surveys are dropped before any other field of a row (or any file) is
used. All positions are original picture pixels.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Optional, Protocol

from symsorter.marks.importers._join import JoinIndex
from symsorter.marks.importers.survey_mark import ImportReport
from symsorter.marks.labels import map_label
from symsorter.marks.schema import VIEWS, RowError, make_row, validate_row
from symsorter.marks.sealed import (
    Seal, open_rows, site_day_of_flight, site_day_of_stem)

SOURCE_KIND = "sorted_thumb"

_THUMB_RE = re.compile(r"^\d+_(.+?)_det_(\d+)_")
REQUIRED_COLUMNS = ("view", "crop_basename", "flight", "x1", "y1", "x2", "y2",
                    "confidence", "class_name", "original_image", "status")


class CsvError(ValueError):
    """thumb_roi.csv does not have the expected shape (message names columns only)."""


class BoxLookup(Protocol):
    def box_for(self, thumb_name: str) -> Optional[tuple]:
        """(image_stem, [x1, y1, x2, y2]) for a thumbnail name, or None."""


def parse_thumb_name(name):
    """(image_stem, det_index) from a thumbnail file name, or None."""
    m = _THUMB_RE.match(name)
    if m is None:
        return None
    return m.group(1), int(m.group(2))


def _stem_of_path(text):
    last = re.split(r"[/\\]", text.strip())[-1]
    dot = last.rfind(".")
    return last[:dot] if dot > 0 else last


def _stem_in_flight(stem, flight):
    sd = site_day_of_stem(stem)
    return sd is not None and sd == site_day_of_flight(flight)


def _box_row(flight, image, box, label, view, false_positive, ref, detector, now,
             source_label=None):
    row = make_row(
        survey=flight, image=image, shape="box", points=[box[:2], box[2:4]],
        label=label, view=view, false_positive=false_positive,
        certainty="checked", by="observer", source_kind=SOURCE_KIND,
        source_ref=ref, time=now, time_is_import=True, detector=detector,
        source_label=source_label)
    validate_row(row)
    return row


def _turtle_rows(flight, roi_csv, seal, joiner, now, point_merge_px, report, out):
    want = flight.strip().upper()
    with open(roi_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise CsvError("thumb_roi.csv is missing columns: " + ", ".join(missing))
        for rec in open_rows(reader, seal, flight_key="flight", stem_key=None):
            if str(rec.get("flight", "")).strip().upper() != want:
                continue
            image = _stem_of_path(str(rec.get("original_image", "")))
            if seal.is_sealed_stem(image):
                continue
            if not _stem_in_flight(image, flight):
                report.skipped_shapes += 1
                continue
            if str(rec.get("status", "")).strip() != "ok":
                report.skipped_shapes += 1
                continue
            raw_view = str(rec.get("view", "")).strip()
            source_label = "turtle-" + raw_view if raw_view else None
            view = raw_view if raw_view in VIEWS else None
            try:
                box = [float(rec[k]) for k in ("x1", "y1", "x2", "y2")]
                score = float(rec["confidence"])
                row = _box_row(
                    flight, image, box, "turtle", view, False,
                    rec["crop_basename"],
                    {"model": rec["class_name"], "score": score}, now,
                    source_label)
            except (RowError, KeyError, TypeError, ValueError, IndexError):
                report.skipped_shapes += 1
                continue
            joiner.place(row, report, point_merge_px)
            out.append(row)
            report.built += 1


def _walk_rows(flight, sorted_root, boxes, seal, joiner, now, point_merge_px,
               report, out):
    for folder in sorted(p for p in Path(sorted_root).iterdir() if p.is_dir()):
        mapped = map_label(folder.name)
        if mapped is None or mapped[0] == "turtle":
            continue
        label, view, false_positive = mapped
        for path in sorted(p for p in folder.rglob("*") if p.is_file()):
            parsed = parse_thumb_name(path.name)
            if parsed is None:
                continue
            stem = parsed[0]
            if seal.is_sealed_stem(stem):
                continue
            if not _stem_in_flight(stem, flight):
                continue
            found = boxes.box_for(path.name)
            if found is None:
                key = "no_box:" + folder.name
                report.unmapped[key] = report.unmapped.get(key, 0) + 1
                continue
            try:
                image, box = found
                row = _box_row(
                    flight, image, [float(v) for v in box], label, view,
                    false_positive, path.name, {"model": "yolo", "score": None},
                    now, folder.name)
            except (RowError, TypeError, ValueError, IndexError):
                report.skipped_shapes += 1
                continue
            joiner.place(row, report, point_merge_px)
            out.append(row)
            report.built += 1


def sorted_thumb_rows(flight, roi_csv, sorted_root, boxes, seal: Seal,
                      existing_rows, now, point_merge_px):
    """Rows for the observer's sorted thumbnails of one flight, plus a report."""
    seal.refuse(flight)
    report = ImportReport()
    out = []
    joiner = JoinIndex(existing_rows)
    _turtle_rows(flight, roi_csv, seal, joiner, now, point_merge_px, report, out)
    if sorted_root is not None and boxes is not None:
        _walk_rows(flight, sorted_root, boxes, seal, joiner, now, point_merge_px,
                   report, out)
    return out, report
