"""Assemble a blind slice set: poses, cells, sample, reviewer folders, encrypted key.

`run` validates the recipient, the predictor card and the output path before it
creates anything. A failure after that writes `<out>/FAILED` and leaves
`report.json` and `set.json` unwritten. Survey names stay out of the report
and the set card; they go only into the encrypted key.
"""
from __future__ import annotations

import csv
import fnmatch
import json
import math
import shutil
import subprocess
import uuid
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from symsorter.blind.cells import (
    Look,
    build_cells,
    cell_side,
    cluster_animals,
    predictor,
    strata,
)
from symsorter.blind.dots import DotProject, save_project
from symsorter.blind.reviewers import check_ids
from symsorter.blind.exclude import embed_looks, land_like, load_bank
from symsorter.blind.legend import build_legend, legend_record
from symsorter.blind.exifpose import (
    LocalFrame,
    fit_height_offset,
    flights,
    poses_from_exif,
    ROW_SOURCE,
    read_exif,
    read_poses_csv_first,
)
from symsorter.blind.marks import read_labelme
from symsorter.blind.output import (
    KeyWriter,
    check_recipient,
    load_dets_manifest,
    load_model_card,
    sha256_file,
    write_report,
    write_set_card,
    write_slice,
    write_slices_csv,
)
from symsorter.blind.sampling import (
    allocate,
    assign,
    interleave,
    pips,
    sp_order,
    stratum_weights,
    urandom_uniform,
)
from symsorter.review.pose import project, unproject

_STRATA = ("M", "N", "R")
_CAP_RULE = (
    "pi = min(1, n*w) with iterative capping: capped units stay at 1 and "
    "the remainder n - (number capped) is spread over the others in proportion to w"
)
_INTERLEAVE_RULE = (
    "position k goes to the stratum with the largest deficit share*k - count; ties M, N, R"
)
_IMAGE_SUFFIXES = {".jpg", ".jpeg"}


@dataclass(frozen=True)
class BlindOptions:
    """CLI arguments for one blind-slices run. `shares` and `reviewers` are comma strings."""

    surveys: Path
    survey_roots: tuple[Path, ...]
    dets_dir: Path
    golden_root: Path
    out: Path
    gpg_recipient: str
    predictor_card: Path
    budget: int = 1900
    shares: str = "0.25,0.25,0.50"
    lam: float = 0.3
    eps: float = 0.01
    reviewers: str = "a,b,c,d"
    double: float = 0.25
    exclude: tuple[str, ...] = ("*/GRAV/*",)
    height_offsets: Path | None = None
    device: str | None = None
    registry: Path | None = None
    dry_run: bool = False  # count cells per stratum and what the budget would take; write nothing
    poses: str = "csv"  # "csv": survey CSV first, exiftool for the rest; "exif": exiftool for every frame


@dataclass
class _Cell:
    survey_index: int
    survey_line: str
    cell: tuple[int, int]
    stratum: str
    look: Look
    score: float
    turtles: int
    mark_ids: list[str]
    image: Path
    w: float = 0.0
    pi: float = 0.0
    u: float = 0.0


@dataclass
class _Survey:
    line: str
    index: int
    folder: Path
    rows: list
    marks: list
    frame: LocalFrame | None
    offset: float | None
    offset_source: str
    fit_info: dict
    frames_without_labelme: int = 0
    frames_without_pose: int = 0
    frames_unreadable: int = 0  # the detector wrote an "error" line: no picture to cut slices from
    pose_rows: dict = field(default_factory=dict)  # {"csv": n, "exif": n}: where the pose rows came from
    poses: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)
    wh: dict = field(default_factory=dict)
    image_of: dict = field(default_factory=dict)
    side: float = 0.0
    covered: dict = field(default_factory=dict)
    uncovered: int = 0
    animals: list = field(default_factory=list)
    excluded: set = field(default_factory=set)
    stratum_of: dict = field(default_factory=dict)
    scores: dict = field(default_factory=dict)
    turtle_counts: dict = field(default_factory=dict)
    mark_ids: dict = field(default_factory=dict)
    dets: dict = field(default_factory=dict)


def run(
    opts: BlindOptions,
    *,
    exif_reader=None,
    encoder=None,
    uniform=urandom_uniform,
) -> dict:
    """Draw the set and return the counts report. Writes `<out>/FAILED` if work has started and then raises."""
    if exif_reader is None:
        if opts.poses not in ("csv", "exif"):
            raise ValueError("poses must be csv or exif")
        exif_reader = read_poses_csv_first if opts.poses == "csv" else read_exif
    shares = _parse_shares(opts.shares)
    reviewers = _parse_reviewers(opts.reviewers)
    if opts.registry is not None:
        check_ids(opts.registry, reviewers)
    budget = int(opts.budget)
    double = float(opts.double)
    if budget < 0:
        raise ValueError("budget must be non-negative")
    if not 0.0 < double <= 1.0:
        raise ValueError("double must be between 0 and 1")
    if not Path(opts.surveys).is_file():
        raise ValueError("surveys file not found")
    if not tuple(opts.survey_roots):
        raise ValueError("survey root is required")
    card = load_model_card(opts.predictor_card)
    manifest = load_dets_manifest(opts.dets_dir)
    if manifest["weights_sha256"] != card["weights_sha256"]:
        raise ValueError(
            "dets manifest weights_sha256 does not match the predictor card"
        )
    check_recipient(opts.gpg_recipient)
    if opts.dry_run:
        return _build(opts, None, card, shares, reviewers, budget, double, exif_reader, encoder, uniform)
    out = Path(opts.out)
    if out.exists():
        raise ValueError("output directory already exists")

    out.mkdir(parents=True)
    try:
        return _build(
            opts, out, card, shares, reviewers, budget, double,
            exif_reader, encoder, uniform,
        )
    except Exception as exc:
        (out / "FAILED").write_text(type(exc).__name__ + "\n", encoding="utf-8")
        raise


def _build(opts, out, card, shares, reviewers, budget, double, exif_reader, encoder, uniform) -> dict:
    lines = _survey_lines(Path(opts.surveys))
    patterns = tuple(opts.exclude) or ("*/GRAV/*",)
    overrides = _load_offsets(opts.height_offsets)
    excluded_lines: list[str] = []
    refused = 0
    prepared: list[_Survey] = []
    for line, parts in lines:
        if _excluded(line, patterns):
            excluded_lines.append(line)
            continue
        folder = _locate(parts, opts.survey_roots)
        dets_path = Path(opts.dets_dir) / f"{parts[-1]}.jsonl"
        if folder is None or not dets_path.is_file():
            refused += 1
            continue
        prepared.append(_prepare(line, len(prepared) + 1, folder, dets_path, overrides, exif_reader))

    fitted = [s.offset for s in prepared if s.offset_source == "fit" and s.offset is not None]
    median = float(np.median(np.asarray(fitted, dtype=np.float64))) if fitted else 0.0
    for survey in prepared:
        if survey.offset is None:
            survey.offset = median
            survey.offset_source = "median" if fitted else "zero"

    bank, kinds, bank_encoder = load_bank(opts.golden_root)
    if encoder is None:
        from symsorter.review.encode import DinoEncoder
        encoder = DinoEncoder(device=opts.device)
    total = len(prepared)
    for number, survey in enumerate(prepared, start=1):
        print(f"survey {number}/{total}", flush=True)
        _populate(survey, encoder, bank, kinds, bank_encoder)

    groups = _group_cells(prepared)
    n_eligible = sum(len(groups[name]) for name in _STRATA)
    take = allocate(budget, shares, {name: len(groups[name]) for name in _STRATA})
    took_all = budget >= n_eligible
    if out is None:  # dry run: counts only, nothing written, no random draw
        return {
            "dry_run": True,
            "surveys_used": len(prepared),
            "surveys_excluded": len(excluded_lines),
            "surveys_refused": refused,
            "strata": {name: len(groups[name]) for name in _STRATA},
            "would_take": {name: int(take[name]) for name in _STRATA},
            "budget": budget,
            "took_all": took_all,
            "excluded_land": sum(len(survey.excluded) for survey in prepared),
            "animals": sum(len(survey.animals) for survey in prepared),
            "frames_without_pose": sum(survey.frames_without_pose for survey in prepared),
            "frames_unreadable": sum(survey.frames_unreadable for survey in prepared),
            "pose_rows": _sum_pose_rows(prepared),
            "reviewers": len(reviewers),
            "slices_per_reviewer_approx": round(min(budget, n_eligible) * (1 + double) / max(1, len(reviewers))),
        }
    u_all = np.asarray(uniform(n_eligible), dtype=np.float64)
    if u_all.shape != (n_eligible,):
        raise ValueError("uniform draw has the wrong length")
    chosen, draw = _select(groups, take, u_all, opts.lam, opts.eps)
    sequence = interleave(take) if n_eligible else []
    queues = {name: deque(chosen[name]) for name in _STRATA}
    ordered = [queues[name].popleft() for name in sequence]
    assignments = assign(len(ordered), reviewers, double)

    set_uuid = str(uuid.uuid4())
    review_of = {name: str(uuid.uuid4()) for name in reviewers}
    slice_ids = [str(uuid.uuid4()) for _ in ordered]
    per_reviewer: dict[str, list[str]] = {name: [] for name in reviewers}
    csv_rows = []
    for index, (cell, who, sid) in enumerate(zip(ordered, assignments, slice_ids)):
        x0, y0 = cell.look.window()
        for name in who:
            dest = _reviewer_dir(out, name, review_of[name]) / "images" / f"{sid}.jpg"
            write_slice(cell.image, x0, y0, dest)
            per_reviewer[name].append(sid)
        csv_rows.append({
            "slice_uuid": sid,
            "review_uuids": [review_of[name] for name in who],
            "stratum": cell.stratum,
            "survey_index": cell.survey_index,
            "order": index,
            "pi": cell.pi,
            "w": cell.w,
            "oceane_turtles": cell.turtles,
            "predictor_score": cell.score,
        })

    flights_sliced = _flight_names(prepared)
    legend_rel: dict[str, str | None] | None = None
    legend_src: Path | None = None
    for name in reviewers:
        directory = _reviewer_dir(out, name, review_of[name])
        directory.mkdir(parents=True, exist_ok=True)
        legend_dir = directory / "legend"
        if legend_rel is None or legend_src is None:
            legend_rel = build_legend(opts.golden_root, legend_dir, flights_sliced)
            legend_src = legend_dir
        else:
            shutil.copytree(legend_src, legend_dir)
        save_project(directory, DotProject(
            set_uuid, review_of[name], name, tuple(per_reviewer[name]),
            legend=legend_rel,
        ))

    write_slices_csv(out / "slices.csv", csv_rows)
    manifest_sha = sha256_file(Path(opts.dets_dir) / "manifest.json")
    records = _key_records(
        opts, prepared, excluded_lines, groups, ordered, assignments,
        set_uuid, review_of, slice_ids, reviewers, shares, budget, double,
        draw, took_all, card, manifest_sha,
    )
    with KeyWriter(out / "key.jsonl.gpg", opts.gpg_recipient) as writer:
        for record in records:
            writer.write(record)

    strata_counts = {name: len(groups[name]) for name in _STRATA}
    pose_source = {"dewarp": 0, "nominal": 0}
    for survey in prepared:
        counts = Counter(survey.sources.values())
        pose_source["dewarp"] += counts.get("dewarp", 0)
        pose_source["nominal"] += counts.get("nominal", 0)
    effort = _effort(reviewers, per_reviewer, assignments)
    report = {
        "set_uuid": set_uuid,
        "surveys_used": len(prepared),
        "surveys_excluded": len(excluded_lines),
        "surveys_refused": refused,
        "strata": strata_counts,
        "excluded_land": sum(len(survey.excluded) for survey in prepared),
        "uncovered": sum(survey.uncovered for survey in prepared),
        "animals": sum(len(survey.animals) for survey in prepared),
        "animals_split": sum(animal.split for survey in prepared for animal in survey.animals),
        "frames_without_labelme": sum(survey.frames_without_labelme for survey in prepared),
        "frames_without_pose": sum(survey.frames_without_pose for survey in prepared),
        "frames_unreadable": sum(survey.frames_unreadable for survey in prepared),
        "pose_source": pose_source,
        "pose_rows": _sum_pose_rows(prepared),
        "took_all": took_all,
        "budget": budget,
        "n_slices": len(ordered),
        "effort": effort,
    }
    if took_all:
        report["note"] = "budget exceeds population; every eligible cell taken"
    # Counts files last, so a crash before this does not look like a finished set.
    write_report(out / "report.json", report)
    write_set_card(out, _set_card(
        out, set_uuid, card, opts, reviewers, review_of, shares, budget, double,
        len(prepared), encoder, pose_source, manifest_sha,
    ))
    return report


def _pose_rows(rows) -> dict:
    """Count rows by origin. Rows from a reader that doesn't tag them count as exif."""
    counts = Counter(row.get(ROW_SOURCE, "exif") for row in rows)
    return {"csv": counts.get("csv", 0), "exif": counts.get("exif", 0)}


def _sum_pose_rows(surveys) -> dict:
    return {
        "csv": sum(survey.pose_rows.get("csv", 0) for survey in surveys),
        "exif": sum(survey.pose_rows.get("exif", 0) for survey in surveys),
    }


def _prepare(line, index, folder, dets_path, overrides, exif_reader) -> _Survey:
    dets, unreadable = _load_dets_and_unreadable(dets_path)
    frames = [path for path in _frame_paths(folder) if path.stem not in unreadable]
    image_of = {path.stem: path for path in frames}
    rows = list(exif_reader(frames))
    marks = []
    without_labelme = 0
    for path in frames:
        labelme = path.with_suffix(".json")
        if not labelme.is_file():
            without_labelme += 1
        marks.extend(read_labelme(labelme))
    frame = _local_frame(rows)
    info = {"pairs": None, "spread_at_0": None, "spread_best": None}
    if line in overrides:
        offset, source = overrides[line], "override"
    elif frame is None:
        offset, source = None, "unfitted"
    else:
        offset, fitted = fit_height_offset(rows, frame, marks)
        info = {
            "pairs": fitted.get("pairs"),
            "spread_at_0": fitted.get("spread_at_0"),
            "spread_best": fitted.get("spread_best"),
        }
        source = "fit" if offset is not None else "unfitted"
    survey = _Survey(
        line=line, index=index, folder=folder, rows=rows, marks=marks, frame=frame,
        offset=offset, offset_source=source, fit_info=info,
        frames_without_labelme=without_labelme,
        frames_without_pose=0,
        image_of=image_of,
        dets=dets,
        frames_unreadable=len(unreadable),
        pose_rows=_pose_rows(rows),
    )
    return survey


def _populate(survey: _Survey, encoder, bank, kinds, bank_encoder) -> None:
    if survey.frame is None or survey.offset is None:
        survey.frames_without_pose = len(survey.image_of)
        return
    poses, _dropped, sources = poses_from_exif(survey.rows, survey.frame, float(survey.offset))
    poses = {stem: pose for stem, pose in poses.items() if stem in survey.image_of}
    sources = {stem: sources[stem] for stem in poses}
    survey.poses = poses
    survey.sources = sources
    survey.frames_without_pose = sum(1 for stem in survey.image_of if stem not in poses)
    survey.wh = _wh(survey.rows, poses)
    if not poses:
        return
    survey.side = cell_side(poses)
    covered, uncovered = build_cells(poses, survey.wh, survey.side)
    survey.covered = covered
    survey.uncovered = uncovered
    flight_of = flights(poses)
    survey.animals = cluster_animals(survey.marks, poses, flight_of, survey.side)
    turtle_cells = {animal.cell for animal in survey.animals if animal.cell in covered}
    counts: dict[tuple[int, int], int] = defaultdict(int)
    mids: dict[tuple[int, int], list[str]] = defaultdict(list)
    for animal in survey.animals:
        if animal.cell not in covered:
            continue
        counts[animal.cell] += 1
        mids[animal.cell].extend(mark.mark_id for mark in animal.marks)
    survey.turtle_counts = dict(counts)
    survey.mark_ids = dict(mids)

    cells = sorted(covered)
    looks = [covered[cell] for cell in cells]
    flags = _land_flags(looks, survey.image_of, encoder, bank, kinds, bank_encoder)
    excluded = {cell for cell, flag in zip(cells, flags) if bool(flag)}
    excluded -= turtle_cells
    survey.excluded = excluded
    survey.stratum_of = strata(set(covered), excluded, turtle_cells)
    survey.scores = {
        cell: predictor(look, survey.dets.get(look.frame, []))
        for cell, look in covered.items()
    }


def _land_flags(looks, image_of, encoder, bank, kinds, bank_encoder):
    """Beach/boat votes, in look order. Crops are embedded in small batches.

    One LAKE survey is thousands of looks; embedding them in one list holds
    every crop in memory at once.
    """
    if not looks:
        return []
    # Batch in frame order so each frame is decoded once, then restore look order.
    order = sorted(range(len(looks)), key=lambda i: str(looks[i].frame))
    out = np.zeros(len(looks), dtype=bool)
    step = 64
    for start in range(0, len(order), step):
        idx = order[start:start + step]
        emb = embed_looks(
            [looks[i] for i in idx], image_of, encoder, bank_encoder=bank_encoder,
        )
        out[idx] = land_like(emb, bank, kinds)
    return out


def _group_cells(surveys: list[_Survey]) -> dict[str, list[_Cell]]:
    groups: dict[str, list[_Cell]] = {name: [] for name in _STRATA}
    for survey in surveys:
        for cell, name in survey.stratum_of.items():
            look = survey.covered[cell]
            groups[name].append(_Cell(
                survey_index=survey.index,
                survey_line=survey.line,
                cell=cell,
                stratum=name,
                look=look,
                score=float(survey.scores.get(cell, 0.0)),
                turtles=int(survey.turtle_counts.get(cell, 0)),
                mark_ids=list(survey.mark_ids.get(cell, ())),
                image=survey.image_of[look.frame],
            ))
    for name in _STRATA:
        groups[name].sort(key=lambda item: (item.survey_index, item.cell[0], item.cell[1]))
    return groups


def _select(groups, take, u_all, lam, eps):
    chosen = {name: [] for name in _STRATA}
    draw: list[float] = []
    offset = 0
    for name in _STRATA:
        group = groups[name]
        size = len(group)
        if size == 0:
            continue
        u = u_all[offset:offset + size]
        offset += size
        if name == "M":
            scores = np.ones(size, dtype=np.float64)
        else:
            scores = np.array([cell.score for cell in group], dtype=np.float64)
        survey_idx = np.array([cell.survey_index for cell in group])
        weights = stratum_weights(survey_idx, scores, lam, eps)
        pi = pips(float(take[name]), weights)
        for i, cell in enumerate(group):
            cell.w = float(weights[i])
            cell.pi = float(pi[i])
            cell.u = float(u[i])
            draw.append(cell.u)
        order = sp_order(weights, u)
        chosen[name] = [group[int(i)] for i in order[:int(take[name])]]
    return chosen, draw


def _key_records(
    opts, surveys, excluded_lines, groups, ordered, assignments,
    set_uuid, review_of, slice_ids, reviewers, shares, budget, double,
    draw, took_all, card, dets_manifest_sha256: str | None = None,
) -> list[dict]:
    records: list[dict] = [{
        "kind": "run",
        "set_uuid": set_uuid,
        "git_commit": _git_commit(),
        "dets_manifest_sha256": dets_manifest_sha256,
        "cli_version": _cli_version(),
        "budget": budget,
        "shares": shares,
        "lam": float(opts.lam),
        "eps": float(opts.eps),
        "double": double,
        "cap_rule": _CAP_RULE,
        "interleave_rule": _INTERLEAVE_RULE,
        "u": draw,
        "took_all": took_all,
        "review_uuids": review_of,
        "args": _args_dict(opts),
        "legend": legend_record(opts.golden_root, _flight_names(surveys)),
    }]
    for survey in surveys:
        counts = Counter(survey.stratum_of.values())
        source = Counter(survey.sources.values())
        records.append({
            "kind": "survey",
            "survey": survey.line,
            "index": survey.index,
            "excluded_by_pattern": False,
            "strata": {name: counts.get(name, 0) for name in _STRATA},
            "excluded_land": len(survey.excluded),
            "uncovered": survey.uncovered,
            "offset": survey.offset,
            "offset_source": survey.offset_source,
            "pairs": survey.fit_info.get("pairs"),
            "spread_at_0": survey.fit_info.get("spread_at_0"),
            "spread_best": survey.fit_info.get("spread_best"),
            "pose_source": {
                "dewarp": source.get("dewarp", 0),
                "nominal": source.get("nominal", 0),
            },
            "pose_rows": dict(survey.pose_rows),
            "frames_without_labelme": survey.frames_without_labelme,
            "frames_without_pose": survey.frames_without_pose,
            "animals": len(survey.animals),
            "animals_split": sum(animal.split for animal in survey.animals),
        })
        for cell, look in sorted(survey.covered.items()):
            if cell not in survey.excluded:
                continue
            x0, y0 = look.window()
            records.append({
                "kind": "excluded",
                "survey": survey.line,
                "survey_index": survey.index,
                "cell": [int(cell[0]), int(cell[1])],
                "frame": look.frame,
                "window": [int(x0), int(y0)],
                "reason": "land",
            })
        for animal in survey.animals:
            records.append({
                "kind": "animal",
                "survey": survey.line,
                "survey_index": survey.index,
                "aid": animal.aid,
                "x": float(animal.x),
                "y": float(animal.y),
                "cell": [int(animal.cell[0]), int(animal.cell[1])],
                "split": bool(animal.split),
                "marks": [
                    {
                        "frame": mark.frame,
                        "label": mark.label,
                        "u": float(mark.u),
                        "v": float(mark.v),
                        "mark_id": mark.mark_id,
                    }
                    for mark in animal.marks
                ],
                "cells": _mark_cells(animal, survey.poses, survey.side),
            })
    for name in _STRATA:
        for cell in groups[name]:
            records.append({
                "kind": "cell",
                "survey_index": cell.survey_index,
                "cell": [int(cell.cell[0]), int(cell.cell[1])],
                "stratum": cell.stratum,
                "frame": cell.look.frame,
                "w": cell.w,
                "u": cell.u,
                "pi": cell.pi,
                "score": cell.score,
            })
    survey_of = {survey.index: survey for survey in surveys}
    for index, (cell, who, sid) in enumerate(zip(ordered, assignments, slice_ids)):
        x0, y0 = cell.look.window()
        survey = survey_of[cell.survey_index]
        records.append({
            "kind": "slice",
            "slice": sid,
            "survey": cell.survey_line,
            "survey_index": cell.survey_index,
            "frame": cell.look.frame,
            "window": [int(x0), int(y0)],
            "cell": [int(cell.cell[0]), int(cell.cell[1])],
            "centre": [float(cell.look.u), float(cell.look.v)],
            "mark_ids": list(cell.mark_ids),
            "marks": _marks_in_slice_px(
                survey.animals, cell.cell, cell.look, survey.poses,
            ),
            "stratum": cell.stratum,
            "order": index,
            "review_uuids": [review_of[name] for name in who],
            "pi": cell.pi,
            "w": cell.w,
            "predictor_score": cell.score,
            "oceane_turtles": cell.turtles,
        })
    for line in excluded_lines:
        records.append({"kind": "survey", "survey": line, "excluded_by_pattern": True})
    return records


def _set_card(out, set_uuid, card, opts, reviewers, review_of, shares, budget, double,
              n_flights, encoder, _pose_source, dets_manifest_sha256: str) -> dict:
    return {
        "set_uuid": set_uuid,
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": _git_commit(),
        "cli_version": _cli_version(),
        "predictor": {
            "name": card["name"],
            "sha256": card["weights_sha256"],
            "card_sha256": sha256_file(opts.predictor_card),
        },
        "golden_reject": _reject_versions(opts.golden_root),
        "encoder": getattr(encoder, "name", ""),
        "budget": budget,
        "shares": shares,
        "lam": float(opts.lam),
        "eps": float(opts.eps),
        "double": double,
        "review_uuids": [review_of[name] for name in reviewers],
        "slices_csv_sha256": sha256_file(out / "slices.csv"),
        "key_sha256": sha256_file(out / "key.jsonl.gpg"),
        "dets_manifest_sha256": dets_manifest_sha256,
        "n_flights": n_flights,
    }


def _effort(reviewers, per_reviewer, assignments) -> dict:
    per = []
    for name in reviewers:
        count = len(per_reviewer[name])
        per.append({
            "reviewer_id": name,
            "slices": count,
            "hours_20s": count * 20 / 3600.0,
            "hours_30s": count * 30 / 3600.0,
        })
    doubles = sum(1 for who in assignments if len(who) > 1)
    unique = len(assignments)
    return {
        "unique": unique,
        "doubles": doubles,
        "slice_reviews": unique + doubles,
        "per_reviewer": per,
    }


def _marks_in_slice_px(animals, cell, look, poses) -> list[dict]:
    """Turtle marks of this cell's animals, in slice pixels.

    A mark on the look frame is copied directly. A mark on another frame is
    projected to the ground and unprojected into the look frame, then the
    window origin is subtracted. Marks outside the 752 window are kept.
    """
    x0, y0 = look.window()
    look_pose = poses.get(look.frame)
    cell_key = (int(cell[0]), int(cell[1]))
    out: list[dict] = []
    for animal in animals:
        if animal.cell != cell_key:
            continue
        for mark in animal.marks:
            if mark.frame == look.frame:
                u, v = float(mark.u), float(mark.v)
                on_look = True
            else:
                pose = poses.get(mark.frame)
                if pose is None or look_pose is None:
                    continue
                try:
                    east, north = project(pose, mark.u, mark.v)
                    u, v = unproject(look_pose, east, north)
                except ValueError:
                    continue
                u, v = float(u), float(v)
                on_look = False
            out.append({
                "mark_id": mark.mark_id,
                "label": mark.label,
                "x": u - x0,
                "y": v - y0,
                "on_look": on_look,
            })
    return out


def _mark_cells(animal, poses, side) -> list[list[int]]:
    if side <= 0:
        return []
    cells = []
    for mark in animal.marks:
        pose = poses.get(mark.frame)
        if pose is None:
            continue
        try:
            east, north = project(pose, mark.u, mark.v)
        except ValueError:
            continue
        cells.append([int(math.floor(east / side)), int(math.floor(north / side))])
    return cells


def _wh(rows, poses) -> dict[str, tuple[int, int]]:
    wh = {}
    for row in rows:
        stem = Path(str(row.get("SourceFile") or "")).stem
        if stem not in poses:
            continue
        wh[stem] = (int(float(row["ImageWidth"])), int(float(row["ImageHeight"])))
    missing = [stem for stem in poses if stem not in wh]
    if missing:
        raise ValueError("posed frame is missing its image size")
    return wh


def _local_frame(rows) -> LocalFrame | None:
    lats, lons = [], []
    for row in rows:
        lat, lon = row.get("GPSLatitude"), row.get("GPSLongitude")
        if lat is None or lon is None or lat == "" or lon == "":
            continue
        try:
            lats.append(float(lat))
            lons.append(float(lon))
        except (TypeError, ValueError):
            continue
    if not lats:
        return None
    return LocalFrame(sum(lats) / len(lats), sum(lons) / len(lons))


def _frame_paths(folder: Path) -> list[Path]:
    return sorted(
        (path for path in folder.iterdir()
         if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES),
        key=lambda path: path.name,
    )


def _load_dets(path: Path) -> dict[str, list]:
    return _load_dets_and_unreadable(path)[0]


def _load_dets_and_unreadable(path: Path) -> tuple[dict[str, list], set[str]]:
    """Dets by frame stem, and the stems the predictor could not read (lines with "error")."""
    out: dict[str, list] = {}
    unreadable: set[str] = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        stem = Path(str(record.get("frame") or "")).stem
        if not stem:
            continue
        if record.get("error"):
            unreadable.add(stem)
            out.pop(stem, None)
            continue
        unreadable.discard(stem)
        out[stem] = list(record.get("dets") or [])
    return out, unreadable


def _load_offsets(path: Path | None) -> dict[str, float]:
    if path is None:
        return {}
    out = {}
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            survey = (row.get("survey") or "").strip()
            if survey:
                out[survey] = float(row["offset"])
    return out


def _survey_lines(path: Path) -> list[tuple[str, list[str]]]:
    found = []
    for index, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split("/")
        if len(parts) != 3 or any(part in ("", ".", "..") for part in parts):
            raise ValueError(f"survey line {index} must be country/site/flight")
        found.append((line, parts))
    return found


def _excluded(line: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatch(line, pattern) for pattern in patterns)


def _locate(parts: list[str], roots) -> Path | None:
    for root in roots:
        candidate = Path(root).joinpath(*parts)
        if candidate.is_dir():
            return candidate
    return None


def _flight_names(surveys) -> set[str]:
    """Last path part of each survey line being sliced."""
    return {survey.line.strip().rstrip("/").split("/")[-1] for survey in surveys}


def _reject_versions(golden_root: Path) -> list[str]:
    reject = Path(golden_root) / "reject"
    if not reject.is_dir():
        return []
    names = [path.name for path in reject.iterdir() if path.is_dir() and path.name in {"v1", "v2"}]
    return sorted(names, key=lambda name: int(name[1:]))


def _args_dict(opts: BlindOptions) -> dict:
    return {
        "surveys": str(opts.surveys),
        "survey_roots": [str(path) for path in opts.survey_roots],
        "dets_dir": str(opts.dets_dir),
        "golden_root": str(opts.golden_root),
        "out": str(opts.out),
        "budget": int(opts.budget),
        "shares": opts.shares,
        "lam": float(opts.lam),
        "eps": float(opts.eps),
        "reviewers": opts.reviewers,
        "double": float(opts.double),
        "exclude": list(opts.exclude),
        "height_offsets": None if opts.height_offsets is None else str(opts.height_offsets),
        "gpg_recipient": opts.gpg_recipient,
        "predictor_card": str(opts.predictor_card),
        "device": opts.device,
    }


def _git_commit() -> str:
    try:
        text = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return text.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _cli_version() -> str:
    try:
        from importlib.metadata import version
        return version("symsorter")
    except Exception:
        return "0.1.0"


def _parse_shares(text: str) -> dict[str, float]:
    parts = [part.strip() for part in str(text).split(",")]
    if len(parts) != 3:
        raise ValueError("shares must be three numbers M,N,R")
    try:
        values = [float(part) for part in parts]
    except ValueError:
        raise ValueError("shares must be three numbers M,N,R") from None
    if any(value < 0 for value in values) or sum(values) <= 0:
        raise ValueError("shares must be non-negative and not all zero")
    return {"M": values[0], "N": values[1], "R": values[2]}


def _reviewer_dir(out: Path, reviewer_id: str, review_uuid: str) -> Path:
    return Path(out) / f"reviewer-{reviewer_id}-{review_uuid[:8]}"


def _parse_reviewers(text: str) -> list[str]:
    names = [part.strip() for part in str(text).split(",") if part.strip()]
    if len(names) < 2:
        raise ValueError("at least two reviewers are required")
    if len(set(names)) != len(names):
        raise ValueError("reviewer names must be unique")
    return names
