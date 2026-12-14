"""marks-pose: append each photo's pose (position, height, angles, camera) to marks_pose.jsonl.
marks-locate: append each register entry's provisional ground position.

Both print counts only: never a position, height, offset, or a path inside
the survey.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import typer

from symsorter.blind.exifpose import survey_csv
from symsorter.commands.marks import (
    CommandError, _guarded, _in_sealed_folder, _load_seal, _require_valid)
from symsorter.marks.locate import (
    latest_retirements, position_rows)
from symsorter.marks.register import (
    append_rows, read_open_register, register_path)
from symsorter.marks import pose_inputs
from symsorter.marks.pose_inputs import (
    REQUIRED_TAGS, exif_records, load_calibration, read_offsets,
    stem_of_this_survey, table_records)
from symsorter.marks.pose_table import (
    PoseReport, append_pose_rows, build_pose_rows, latest_poses, pose_path,
    read_pose_table)
from symsorter.outline.frames import IMAGE_EXTS

NO_OFFSET = "no height offset for this flight: no pose rows written"
NO_OFFSET_UNREADABLE = ("no height offset for this flight (%d rows in the "
                        "offsets file have a flight name that could not be read)")


def _print_report(report: PoseReport) -> None:
    for name in PoseReport.__dataclass_fields__:
        typer.echo("%s: %d" % (name, getattr(report, name)))


def _photos(survey: Path, flight: str, seal):
    """({picture stem: path}, not_this_survey) for picture files directly in the folder."""
    photos = {}
    seen = set()
    skipped = 0
    for path in sorted(survey.iterdir()):
        if path.name.startswith("._") or path.suffix.lower() not in IMAGE_EXTS \
                or not path.is_file():
            continue
        if not stem_of_this_survey(path.stem, flight, seal):
            skipped += 1
            continue
        if path.stem.casefold() in seen:
            continue
        seen.add(path.stem.casefold())
        photos[path.stem] = path
    return photos, skipped


def _calibrations(survey: Path, uncorrected, corrected):
    out = {}
    for mode, given in (("uncorrected", uncorrected), ("corrected", corrected)):
        path = Path(given) if given is not None else \
            pose_path(survey).parent / ("calibration_%s.json" % mode)
        if given is None and not path.is_file():
            continue
        out[mode] = load_calibration(path, mode)
    return out


@_guarded("pose")
def marks_pose_command(survey: Path, sealed: Path, height_offsets: Path,
                       calibration_uncorrected: Optional[Path] = None,
                       calibration_corrected: Optional[Path] = None,
                       dry_run: bool = False, retire: bool = False) -> None:
    survey = Path(survey)
    flight = survey.name
    seal = _load_seal(sealed, flight)
    for option, path in (("--height-offsets", height_offsets),
                         ("--calibration-uncorrected", calibration_uncorrected),
                         ("--calibration-corrected", calibration_corrected)):
        if path is not None and _in_sealed_folder(seal, path):
            raise CommandError(
                "%s is inside a sealed survey folder; refused" % option)
    if not survey.is_dir():
        raise CommandError("survey folder not found")
    if not Path(height_offsets).is_file():
        raise CommandError("cannot read --height-offsets")
    try:
        offset, unreadable = read_offsets(Path(height_offsets), flight, seal)
    except (OSError, UnicodeDecodeError):
        raise CommandError("cannot read --height-offsets") from None
    if offset is None:
        typer.echo(NO_OFFSET_UNREADABLE % unreadable if unreadable else NO_OFFSET)
        typer.echo("written: 0")
        raise typer.Exit(2)
    offset_m, method = offset
    calibrations = _calibrations(
        survey, calibration_uncorrected, calibration_corrected)
    table_path = pose_path(survey)
    existing = read_pose_table(table_path, flight)

    photos, not_this_survey = _photos(survey, flight, seal)
    table = {}
    csv_path = survey_csv(survey)
    if csv_path is not None:
        try:
            table, dropped = table_records(csv_path, flight, seal)
        except (OSError, UnicodeDecodeError):
            raise CommandError("cannot read the survey table") from None
        not_this_survey += dropped
    records, sources, need_exif = {}, {}, []
    for stem, path in photos.items():
        rec = table.get(stem.casefold())
        if rec is not None and all(rec.get(t) for t in REQUIRED_TAGS):
            records[stem], sources[stem] = rec, "survey_table"
        else:
            need_exif.append(path)
    if need_exif:
        got = exif_records(need_exif, exif=pose_inputs.read_exif)
        for path in need_exif:
            records[path.stem] = got.get(path.stem.casefold(), {})
            sources[path.stem] = "exif"

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows, report = build_pose_rows(records, sources, offset_m, method,
                                   calibrations, existing, now)
    report.not_this_survey = not_this_survey
    lost = report.retired
    if dry_run:
        typer.echo("dry run: nothing written; written counts the rows a run would add")
        _print_report(report)
    if lost and not retire:
        raise CommandError(
            "%d photos that have a pose would lose it; fix the inputs or "
            "pass --retire" % lost)
    if dry_run:
        return
    report.written = append_pose_rows(table_path, flight, rows)
    _print_report(report)


@_guarded("locate")
def marks_locate_command(survey: Path, sealed: Path,
                         dry_run: bool = False) -> None:
    survey = Path(survey)
    flight = survey.name
    seal = _load_seal(sealed, flight)
    if not survey.is_dir():
        raise CommandError("survey folder not found")
    table_path = pose_path(survey)
    if not table_path.exists():
        raise CommandError("no pose table for this survey; run marks-pose first")
    reg = register_path(survey)
    if not reg.exists():
        raise CommandError("no register for this survey")
    _, rows = read_open_register(reg, flight, seal)
    _require_valid(rows)
    table = read_pose_table(table_path, flight)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    new, report = position_rows(flight, rows, latest_poses(table), now,
                                retired=latest_retirements(table))
    appended = 0
    if not dry_run:
        # locate has already decided what is new: a position dropped by a
        # retraction is written again even though an identical row exists.
        appended = append_rows(reg, flight, new, dedup=False)
    typer.echo("located: %d" % report.located)
    typer.echo("moved: %d" % report.moved)
    typer.echo("appended: %d" % appended)
    for name in ("up_to_date", "no_pose", "not_projectable", "withdrawn"):
        typer.echo("%s: %d" % (name, getattr(report, name)))
