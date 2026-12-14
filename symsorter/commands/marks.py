"""Commands for the per-survey marks register: check, import, match."""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import typer

from symsorter.marks import matching
from symsorter.marks.register import (
    RegisterError, append_rows, read_register, register_path)
from symsorter.marks.schema import RowError, validate_row
from symsorter.marks.sealed import Seal, SealedError
from symsorter.marks.state import current_entries


def _refuse(sealed, flight):
    """Exit with an error if the flight is sealed (or the seal list is bad)."""
    try:
        Seal.load(Path(sealed)).refuse(flight)
    except SealedError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1)
    except OSError:
        typer.echo("cannot read the sealed list", err=True)
        raise typer.Exit(1)


def marks_check_command(register: Path, sealed: Path) -> None:
    register = Path(register)
    _refuse(sealed, register.parent.name)
    try:
        _, rows = read_register(register)
        for r in rows:
            validate_row(r)
    except (RegisterError, RowError) as e:
        typer.echo(str(e))
        raise typer.Exit(1)
    typer.echo("ok: %d rows, %d entries" % (len(rows), len(current_entries(rows))))


def marks_import_command(source: str, survey: Path, sealed: Path,
                         roi_csv: Optional[Path], sorted_root: Optional[Path],
                         dry_run: bool) -> None:
    survey = Path(survey)
    flight = survey.name
    seal_obj = None
    try:
        seal_obj = Seal.load(Path(sealed))
        seal_obj.refuse(flight)
    except SealedError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1)
    except OSError:
        typer.echo("cannot read the sealed list", err=True)
        raise typer.Exit(1)
    if source not in ("survey_mark", "sorted_thumb"):
        typer.echo("unknown --source %s" % source, err=True)
        raise typer.Exit(1)
    if source == "sorted_thumb" and roi_csv is None:
        typer.echo("--roi-csv is required for --source sorted_thumb", err=True)
        raise typer.Exit(1)
    try:
        _, existing = read_register(register_path(survey))
    except RegisterError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if source == "survey_mark":
        from symsorter.marks.importers.survey_mark import survey_mark_rows
        rows, report = survey_mark_rows(
            survey, existing, now, matching.POINT_MERGE_PX)
    else:
        from symsorter.marks.importers.sorted_thumb import sorted_thumb_rows
        rows, report = sorted_thumb_rows(
            flight, Path(roi_csv), sorted_root, None, seal_obj, existing, now,
            matching.POINT_MERGE_PX)
    appended = 0
    if not dry_run:
        appended = append_rows(register_path(survey), flight, rows)
    typer.echo("written: %d" % report.written)
    typer.echo("already_present: %d" % report.already_present)
    typer.echo("appended: %d" % appended)
    typer.echo("unreadable_files: %d" % report.unreadable_files)
    typer.echo("skipped_shapes: %d" % report.skipped_shapes)
    typer.echo("ambiguous_joins: %d" % report.ambiguous_joins)
    for label, n in sorted(report.unmapped.items()):
        typer.echo("unmapped %s: %d" % (label, n))
    if report.unmapped:
        raise typer.Exit(2)


def _read_detections(path):
    """Yield (frame string, dets list) per line."""
    with Path(path).open("r", encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                frame = str(obj["frame"])
                dets = [[float(v) for v in d[:5]] for d in obj.get("dets", [])]
                if any(len(d) < 5 for d in dets):
                    raise ValueError("short det")
            except (ValueError, KeyError, TypeError, AttributeError):
                raise typer.BadParameter("detections line %d is not valid" % n)
            yield frame, dets


def _write_csv(path, columns, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows(rows)


def _is_inside(child, parent):
    try:
        Path(child).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


def marks_match_command(detections: Path, survey: Path, sealed: Path,
                        out: Path) -> None:
    survey = Path(survey)
    _refuse(sealed, survey.name)
    out = Path(out)
    if _is_inside(out, survey):
        typer.echo("--out must not be inside --survey", err=True)
        raise typer.Exit(1)
    try:
        _, rows = read_register(register_path(survey))
    except RegisterError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1)
    entries = current_entries(rows)

    dets = []
    for frame, frame_dets in _read_detections(detections):
        stem = matching.stem_key(frame)
        for d in frame_dets:
            dets.append((stem, d[:4], d[4], frame))
    result = matching.sort_detections(dets, entries, matching.POINT_MERGE_PX)

    new_by_frame = {}
    for n in result["new"]:
        new_by_frame.setdefault(n["tag"], []).append(n["box"] + [n["score"]])

    out.mkdir(parents=True, exist_ok=True)
    _write_csv(
        out / "known.csv",
        ["image", "x1", "y1", "x2", "y2", "score", "entry_id", "label", "view",
         "false_positive", "certainty"],
        [[k["image"]] + k["box"] + [k["score"], k["entry_id"], k["label"],
                                    "" if k["view"] is None else k["view"],
                                    k["false_positive"], k["certainty"]]
         for k in result["known"]])
    _write_csv(
        out / "new.csv", ["image", "x1", "y1", "x2", "y2", "score"],
        [[n["image"]] + n["box"] + [n["score"]] for n in result["new"]])
    _write_csv(
        out / "missed.csv",
        ["image", "entry_id", "view", "certainty", "shape", "points"],
        [[m["image"], m["entry_id"], "" if m["view"] is None else m["view"],
          m["certainty"], m["shape"], json.dumps(m["points"])]
         for m in result["missed"]])
    with (out / "new.jsonl").open("w", encoding="utf-8") as f:
        for frame in new_by_frame:
            f.write(json.dumps({"frame": frame, "dets": new_by_frame[frame]}) + "\n")
    counts = {"known": len(result["known"]), "new": len(result["new"]),
              "missed": len(result["missed"])}
    (out / "match.json").write_text(json.dumps({
        "rule": matching.MATCH_RULE, "point_merge_px": matching.POINT_MERGE_PX,
        "counts": counts, "register_rows": len(rows)}, indent=2), encoding="utf-8")
    for k in ("known", "new", "missed"):
        typer.echo("%s: %d" % (k, counts[k]))
