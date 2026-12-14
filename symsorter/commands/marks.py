"""Commands for the per-survey marks register: check, import, match.

Every command is wrapped so that any failure prints one fixed line to stderr
and exits 1. Only messages written by this package (RegisterError, RowError,
SealedError, CsvError, QueueError, PoseError and the commands' own) are
shown; the text of any other exception is never printed, since it can carry
file content, which may come from a sealed row of a mixed table.
"""
from __future__ import annotations

import csv
import functools
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import typer

from symsorter.marks import matching
from symsorter.marks.importers.sorted_thumb import CsvError
from symsorter.marks.register import (
    RegisterError, append_rows, read_open_register, register_path)
from symsorter.marks.schema import RowError, validate_row
from symsorter.marks.sealed import (
    Seal, SealedError, site_day_of_flight, site_day_of_stem)
from symsorter.marks.state import current_entries


class CommandError(Exception):
    """One of a marks command's own plain messages."""


from symsorter.marks.queue import QueueError  # noqa: E402
from symsorter.marks.pose_inputs import PoseError  # noqa: E402

# Messages of these types (and CommandError) are printed: they must never
# carry a value read from data (a position, height, offset, label or path
# inside a survey), only counts, line numbers, key and option names.
_SHOWN = (RegisterError, RowError, SealedError, CsvError, QueueError, PoseError)


def _guarded(name):
    """Turn every exception but typer.Exit into one stderr line and exit 1."""
    def wrap(fn):
        @functools.wraps(fn)
        def run(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except typer.Exit:
                raise
            except CommandError as e:
                line = "marks-%s failed: %s" % (name, e)
            except _SHOWN as e:
                line = "marks-%s failed: %s: %s" % (name, type(e).__name__, e)
            except Exception as e:  # message withheld: it may hold file content
                line = "marks-%s failed: %s" % (name, type(e).__name__)
            # Raised outside the except blocks, so no traceback or context
            # (and none of its frames' locals) travels with the exit.
            typer.echo(line, err=True)
            raise typer.Exit(1)
        return run
    return wrap


def _load_seal(sealed, flight):
    """Load the sealed list and refuse a sealed or unparseable flight."""
    try:
        seal = Seal.load(Path(sealed))
    except (OSError, UnicodeDecodeError):
        raise CommandError("cannot read the sealed list") from None
    seal.refuse(flight)
    return seal


def row_problems(rows):
    """'line N: message' for every bad or duplicated row (line 1 is the header)."""
    problems = []
    seen = set()
    for i, row in enumerate(rows):
        n = i + 2
        try:
            validate_row(row)
        except RowError as e:
            problems.append("line %d: %s" % (n, e))
            continue
        if row["row_id"] in seen:
            problems.append("line %d: duplicate row_id" % n)
        seen.add(row["row_id"])
    return problems


def _require_valid(rows):
    problems = row_problems(rows)
    if problems:
        raise CommandError(problems[0])


@_guarded("check")
def marks_check_command(register: Path, sealed: Path) -> None:
    register = Path(register)
    flight = register.parent.name
    seal = _load_seal(sealed, flight)
    if not register.exists():
        raise CommandError("register file not found")
    _, rows = read_open_register(register, flight, seal)
    problems = row_problems(rows)
    if problems:
        for line in problems:
            typer.echo("marks-check failed: " + line, err=True)
        raise typer.Exit(1)
    typer.echo("ok: %d rows, %d entries" % (len(rows), len(current_entries(rows))))


@_guarded("import")
def marks_import_command(source: str, survey: Path, sealed: Path,
                         roi_csv: Optional[Path], dry_run: bool,
                         no_survey_marks: bool = False,
                         labels: Optional[Path] = None,
                         queue: Optional[Path] = None,
                         reviewer: Optional[str] = None,
                         allow_unstamped: bool = False) -> None:
    survey = Path(survey)
    flight = survey.name
    seal_obj = _load_seal(sealed, flight)
    if source not in ("survey_mark", "sorted_thumb", "grid_label"):
        raise CommandError("unknown --source %s" % source)
    if source == "grid_label":
        return _import_grid_label(survey, flight, seal_obj, roi_csv, dry_run,
                                  no_survey_marks, labels, queue, reviewer,
                                  allow_unstamped)
    if allow_unstamped or labels is not None or queue is not None or reviewer is not None:
        raise CommandError(
            "--labels, --queue, --reviewer and --allow-unstamped are only for "
            "--source grid_label")
    if source == "sorted_thumb" and roi_csv is None:
        raise CommandError("--roi-csv is required for --source sorted_thumb")
    if source == "survey_mark" and no_survey_marks:
        raise CommandError("--no-survey-marks is only for --source sorted_thumb")
    if not survey.is_dir():
        raise CommandError("survey folder not found")
    reg = register_path(survey)
    _, existing = read_open_register(reg, flight, seal_obj)
    _require_valid(existing)
    kinds = {r["source"]["kind"] for r in existing}
    # Joins depend on import order, so the order is fixed: survey marks first.
    if source == "sorted_thumb" and "survey_mark" not in kinds \
            and not no_survey_marks:
        raise CommandError(
            "import --source survey_mark first (or pass --no-survey-marks "
            "if this survey has no survey marks)")
    if source == "survey_mark" and "sorted_thumb" in kinds:
        raise CommandError(
            "the register already has sorted_thumb rows; survey marks must be "
            "imported before sorted thumbnails")
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if source == "survey_mark":
        from symsorter.marks.importers.survey_mark import survey_mark_rows
        rows, report = survey_mark_rows(
            survey, existing, now, matching.POINT_MERGE_PX, seal=seal_obj)
    else:
        from symsorter.marks.importers.sorted_thumb import sorted_thumb_rows
        if not Path(roi_csv).is_file():
            raise CommandError("cannot read --roi-csv")
        try:
            rows, report = sorted_thumb_rows(
                flight, Path(roi_csv), None, None, seal_obj, existing, now,
                matching.POINT_MERGE_PX)
        except OSError:
            raise CommandError("cannot read --roi-csv") from None
    appended = 0
    if not dry_run:
        appended = append_rows(reg, flight, rows)
    typer.echo("built: %d" % report.built)
    typer.echo("already_present: %d" % report.already_present)
    typer.echo("appended: %d" % appended)
    typer.echo("unreadable_files: %d" % report.unreadable_files)
    typer.echo("skipped_shapes: %d" % report.skipped_shapes)
    typer.echo("ambiguous_joins: %d" % report.ambiguous_joins)
    typer.echo("unrecognised_names: %d" % report.unrecognised_names)
    typer.echo("other_flight: %d" % report.other_flight)
    typer.echo("reviewed_markers: %d" % getattr(report, "reviewed_markers", 0))
    for label, n in sorted(report.unmapped.items()):
        typer.echo("unmapped %s: %d" % (label, n))
    if report.unmapped:
        raise typer.Exit(2)


def _import_grid_label(survey, flight, seal, roi_csv, dry_run,
                       no_survey_marks, labels, queue, reviewer, allow_unstamped):
    from symsorter.blind.reviewers import ID_RE
    from symsorter.marks.importers.grid_label import (
        grid_label_rows, read_grid_labels)
    from symsorter.marks.queue import read_queue
    if labels is None or queue is None or reviewer is None:
        raise CommandError(
            "--labels, --queue and --reviewer are required for "
            "--source grid_label")
    if roi_csv is not None or no_survey_marks:
        raise CommandError(
            "--roi-csv and --no-survey-marks are not for --source grid_label")
    if not ID_RE.fullmatch(reviewer):
        raise CommandError("--reviewer must be a registered reviewer id (R-XXXX)")
    for option, path in (("--labels", labels), ("--queue", queue)):
        if _in_sealed_folder(seal, path):
            raise CommandError(
                "%s is inside a sealed survey folder; refused" % option)
    if not survey.is_dir():
        raise CommandError("survey folder not found")
    table = read_queue(queue)
    if not isinstance(table.get("survey"), str) \
            or table["survey"].casefold() != flight.casefold():
        raise CommandError("the queue was made for a different survey")
    if table.get("reviewer") != reviewer:
        raise CommandError("the queue was made for a different reviewer")
    answers, saved_by = read_grid_labels(labels)
    if saved_by is None and not allow_unstamped:
        raise CommandError("the labels were saved without a reviewer id; "
                           "refused (pass --allow-unstamped to accept them)")
    if saved_by is not None and saved_by != reviewer:
        raise CommandError("the labels were saved by a different reviewer; refused")
    reg = register_path(survey)
    if not reg.exists():
        raise CommandError("no register for this survey")
    _, existing = read_open_register(reg, flight, seal)
    _require_valid(existing)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows, report = grid_label_rows(
        flight, answers, table, reviewer, existing, now, seal)
    appended = 0
    if not dry_run:
        appended = append_rows(reg, flight, rows, dedup=False)
    typer.echo("built: %d" % report.built)
    typer.echo("appended: %d" % appended)
    typer.echo("not_judged: %d" % report.not_judged)
    typer.echo("not_in_queue: %d" % report.not_in_queue)
    typer.echo("entry_gone: %d" % report.entry_gone)
    typer.echo("image_mismatch: %d" % report.image_mismatch)
    for name, n in sorted(report.unknown_class.items()):
        typer.echo("unknown_class %s: %d" % (name, n))
    if report.unknown_class:
        raise typer.Exit(2)


def _bad_line(n):
    raise CommandError("detections line %d is not valid" % n)


def _read_detections(path, seal, flight):
    """([(frame, dets)], unrecognised_names, other_flight) for one survey.

    Each line's frame name is judged before its boxes are read: a sealed
    stem is dropped without a count, a stem that does not parse is counted
    as unrecognised, and a stem from another site or day as other_flight.
    """
    want = site_day_of_flight(flight)
    out = []
    unrecognised = other = 0
    with Path(path).open("r", encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                frame = str(obj["frame"])
            except (ValueError, KeyError, TypeError, AttributeError,
                    IndexError):
                _bad_line(n)
            stem = _frame_stem(frame)
            day = site_day_of_stem(stem)
            if day is None:
                unrecognised += 1
                continue
            if seal.is_sealed_stem(stem):
                continue
            if day != want:
                other += 1
                continue
            try:
                dets = []
                for d in obj.get("dets", []):
                    if len(d) != 5:
                        raise ValueError("wrong number of values")
                    vals = [float(v) for v in d]
                    if not all(math.isfinite(v) for v in vals):
                        raise ValueError("not finite")
                    dets.append(vals)
            except (ValueError, KeyError, TypeError, AttributeError):
                _bad_line(n)
            out.append((frame, dets))
    return out, unrecognised, other


def _in_sealed_folder(seal, path):
    """True if any part of the path, as given or made absolute, is a sealed flight."""
    p = Path(path)
    for part in p.parts + p.absolute().parts:
        name = part.strip().upper()
        if site_day_of_flight(name) is not None and seal.is_sealed_flight(name):
            return True
    return False


def _frame_stem(frame):
    """Frame name without directory (/ or backslash) and extension, case kept."""
    base = frame.replace("\\", "/").split("/")[-1]
    dot = base.rfind(".")
    return base[:dot] if dot > 0 else base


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


@_guarded("match")
def marks_match_command(detections: Path, survey: Path, sealed: Path,
                        out: Path) -> None:
    survey = Path(survey)
    flight = survey.name
    seal = _load_seal(sealed, flight)
    for option, path in (("--detections", detections), ("--out", out)):
        if _in_sealed_folder(seal, path):
            raise CommandError(
                "%s is inside a sealed survey folder; refused" % option)
    out = Path(out)
    if _is_inside(out, survey):
        raise CommandError("--out must not be inside --survey")
    if not survey.is_dir():
        raise CommandError("survey folder not found")
    if not Path(detections).is_file():
        raise CommandError("cannot read --detections")
    reg = register_path(survey)
    if reg.exists():
        _, rows = read_open_register(reg, flight, seal)
        _require_valid(rows)
    else:
        typer.echo("no register for this survey; every detection is new",
                   err=True)
        rows = []
    entries = current_entries(rows)

    lines, unrecognised, other = _read_detections(detections, seal, flight)
    dets = []
    for frame, frame_dets in lines:
        stem = _frame_stem(frame)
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
        "counts": counts,
        "dropped": {"unrecognised_names": unrecognised, "other_flight": other},
        "register_rows": len(rows)}, indent=2), encoding="utf-8")
    for k in ("known", "new", "missed"):
        typer.echo("%s: %d" % (k, counts[k]))
    typer.echo("unrecognised_names: %d" % unrecognised)
    typer.echo("other_flight: %d" % other)
