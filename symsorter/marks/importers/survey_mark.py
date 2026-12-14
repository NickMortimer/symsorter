"""Read the original observer's LabelMe files for one survey into register rows.

Pure: reads the survey folder, writes nothing. All positions are original
picture pixels.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from symsorter.marks.labels import NOT_MARKS, map_label
from symsorter.marks.importers._join import JoinIndex
from symsorter.marks.schema import RowError, make_row, validate_row
from symsorter.marks.sealed import Seal, site_day_of_flight, site_day_of_stem

SOURCE_KIND = "survey_mark"


@dataclass
class ImportReport:
    built: int = 0
    already_present: int = 0
    unreadable_files: int = 0
    unmapped: dict = field(default_factory=dict)
    ambiguous_joins: int = 0
    skipped_shapes: int = 0
    unrecognised_names: int = 0
    other_flight: int = 0
    reviewed_markers: int = 0


def _strip_yolo(label):
    """(label without 'yolo' and one adjacent separator, had_yolo)."""
    low = label.lower()
    i = low.find("yolo")
    if i < 0:
        return label, False
    start, end = i, i + 4
    if start > 0 and label[start - 1] in "_-":
        start -= 1
    elif end < len(label) and label[end] in "_-":
        end += 1
    return label[:start] + label[end:], True


def _shape_points(shape_type, points):
    """(register shape, points) or None when the shape cannot be used."""
    if not isinstance(points, list) or not points:
        return None
    if shape_type == "point":
        return "point", [points[0]]
    if shape_type == "circle":
        return "point", [points[0]]
    if shape_type == "rectangle":
        return ("box", points[:2]) if len(points) >= 2 else None
    if shape_type == "polygon":
        return ("polygon", points) if len(points) >= 3 else None
    return None


def survey_mark_rows(survey_dir, existing_rows, now, point_merge_px, *,
                     seal: Seal):
    """Rows for every observer mark in survey_dir, plus an ImportReport.

    Each file is judged by its NAME before it is opened: a stem of a sealed
    survey is skipped without a count, a stem that does not parse is counted
    as unrecognised_names, and a stem from another site or day as other_flight.
    """
    survey_dir = Path(survey_dir)
    survey = survey_dir.name
    seal.refuse(survey)
    survey_day = site_day_of_flight(survey)
    report = ImportReport()
    new_rows = []

    joiner = JoinIndex(existing_rows)

    for path in sorted(survey_dir.glob("*.json")):
        day = site_day_of_stem(path.stem)
        if day is None:
            report.unrecognised_names += 1
            continue
        if seal.is_sealed_stem(path.stem):
            continue
        if day != survey_day:
            report.other_flight += 1
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            report.unreadable_files += 1
            continue
        shapes = data.get("shapes") if isinstance(data, dict) else None
        if not isinstance(shapes, list):
            continue
        stem = path.stem
        for index, sh in enumerate(shapes):
            if not isinstance(sh, dict):
                report.skipped_shapes += 1
                continue
            raw = str(sh.get("label", ""))
            base, has_yolo = _strip_yolo(raw)
            if base.strip() in NOT_MARKS:
                report.reviewed_markers += 1
                continue
            mapped = map_label(base)
            if mapped is None:
                report.unmapped[raw] = report.unmapped.get(raw, 0) + 1
                continue
            label, view, false_positive = mapped
            sp = _shape_points(sh.get("shape_type"), sh.get("points"))
            if sp is None:
                report.skipped_shapes += 1
                continue
            shape, points = sp
            ref = f"{stem}#{index}"
            detector = {"model": "yolo", "score": None} if has_yolo else None
            kwargs = dict(
                survey=survey, image=stem, shape=shape, points=points,
                label=label, view=view, false_positive=false_positive,
                source_label=raw, certainty="original", by="observer", source_kind=SOURCE_KIND,
                source_ref=ref, time=now, time_is_import=True, detector=detector)
            try:
                row = make_row(**kwargs)
                validate_row(row)
            except (RowError, TypeError, ValueError, IndexError):
                report.skipped_shapes += 1
                continue

            joiner.place(row, report, point_merge_px)
            new_rows.append(row)
            report.built += 1
    return new_rows, report
