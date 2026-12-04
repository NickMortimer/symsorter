"""Build per-flight review candidates: detections -> candidates.json + embeddings.npz."""
from __future__ import annotations

import hashlib
import dataclasses
import json
import shutil
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from symsorter.outline.frames import FrameResolver
from symsorter.outline.survey_lists import SurveyLists, flights_from_ids, read_id_list
from symsorter.review.contract import Candidate, Candidates, make_id, save_embeddings, write_candidates
from symsorter.review.encode import Encoder, encode_frames_chunked
from symsorter.review.grouping import Look, flight_lines, group_looks
from symsorter.review.pose import project, read_pose_csv

Frames = List[Tuple[Path, List[Candidate]]]


def _jsonl(path: Path):
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        if ln.strip():
            yield json.loads(ln)


def read_detections(path: Path, floor: float) -> Frames:
    """Frames as written in the JSONL (resolve them with resolve_frames).
    ``line`` / ``frame_index`` stay None: the spec reserves them for the chase."""
    out: Frames = []
    for rec in _jsonl(path):
        frame = Path(rec["frame"])
        dets = sorted(rec["dets"], key=lambda d: -float(d[4]))  # stable for ties
        items = [
            Candidate(id=make_id(frame.stem, k), frame_stem=frame.stem,
                      box=tuple(float(v) for v in d[:4]), score=float(d[4]))
            for k, d in enumerate(dets) if float(d[4]) >= floor
        ]
        if items:
            out.append((frame, items))
    return out


def read_extras(path: Path) -> Frames:
    by_frame: dict = {}
    for rec in _jsonl(path):
        by_frame.setdefault(Path(rec["frame"]), []).append(rec)
    out: Frames = []
    for frame, recs in by_frame.items():
        items = [
            Candidate(id=make_id(frame.stem, k, extra=True), frame_stem=frame.stem,
                      box=tuple(float(v) for v in r["box"]), score=None,
                      source=str(r.get("source", "extra")))
            for k, r in enumerate(recs)
        ]
        out.append((frame, items))
    return out


def resolve_frames(frames: Frames, flight: str, survey_roots: Sequence[Path]) -> Frames:
    """Map every frame to a file on disk, or raise before anything is written.

    An absolute path is used only if it exists in a folder named for the flight; any other
    entry is looked up by stem with the strict resolver (never a recursive walk)."""
    resolver = FrameResolver([Path(r) for r in survey_roots], strict=True)
    out: Frames = []
    unresolved: List[str] = []
    for frame, items in frames:
        if frame.is_absolute():
            if frame.parent.name != flight:
                raise ValueError(f"frame {frame} is not in a folder named {flight!r}")
            found: Optional[Path] = frame if frame.is_file() else None
        else:
            found = resolver.find(flight, frame.stem)
        if found is None:
            unresolved.append(frame.stem)
        else:
            out.append((found, items))
    if unresolved:
        head = ", ".join(unresolved[:5]) + (", ..." if len(unresolved) > 5 else "")
        raise ValueError(f"{len(unresolved)} frames not found for flight {flight!r} "
                         f"under the survey roots: {head}")
    return out


def _refuse_sealed(sealed: Path, flight: str, survey_id: Optional[str]) -> None:
    lists, _ = SurveyLists.from_files(Path(sealed), None, strict=True)
    if lists.status_for_flight(flight) == "sealed":
        raise ValueError(f"flight {flight!r} is sealed; refusing to build candidates")
    if survey_id is not None:
        ids = read_id_list(Path(sealed))
        if survey_id.strip().rstrip("/") in ids or flights_from_ids([survey_id]) & lists.sealed:
            raise ValueError(f"survey {survey_id!r} is sealed; refusing to build candidates")


def _archive(out_dir: Path) -> None:
    n = 1
    while (out_dir / f"old_v{n}").exists():
        n += 1
    dest = out_dir / f"old_v{n}"
    dest.mkdir()
    for name in ("candidates.json", "embeddings.npz", "decisions.jsonl", "summary.json"):
        if (out_dir / name).exists():
            shutil.move(str(out_dir / name), dest / name)
    for d in sorted(out_dir.iterdir()):
        if d.is_dir() and d.name != dest.name and not d.name.startswith("old_v") and d.name != "_work":
            shutil.move(str(d), dest / d.name)


def _apply_pose(items: List[Candidate], pose: Path, gate: float, max_gap: int):
    """Fill e, n, line, frame_index and group from a pose CSV. Returns (items, grouping dict).

    Candidates on frames without a pose row, or whose box centre projects at/above the horizon,
    get their own group ``nopose#<id>``."""
    try:
        poses = read_pose_csv(pose)
        sha = hashlib.sha256(Path(pose).read_bytes()).hexdigest()
    except OSError as exc:
        raise ValueError(f"cannot read pose csv {Path(pose).name}: {exc.strerror or exc}") from exc
    lines = flight_lines(poses)
    looks, xy = [], {}
    for c in items:
        p = poses.get(c.frame_stem)
        if p is None:
            continue
        try:
            xy[c.id] = project(p, (c.box[0] + c.box[2]) / 2, (c.box[1] + c.box[3]) / 2)
        except ValueError:
            continue
        looks.append(Look(c.id, c.frame_stem, xy[c.id][0], xy[c.id][1], c.score or 0.0))
    groups = group_looks(looks, lines, gate, max_gap)
    out = []
    for c in items:
        if c.id in groups:
            _, line, no = lines[c.frame_stem]
            out.append(dataclasses.replace(c, e=xy[c.id][0], n=xy[c.id][1], line=line,
                                           frame_index=no, group=groups[c.id]))
        else:
            out.append(dataclasses.replace(c, group=f"nopose#{c.id}"))
    no_pose_frames = len({c.frame_stem for c in items if c.frame_stem not in poses})
    grouping = {"method": "link", "gate_m": gate, "max_gap": max_gap,
                "pose_sha256": sha,
                "no_pose_frames": no_pose_frames}
    return out, grouping


def _fingerprint(groups, encoder_name: str) -> str:
    h = hashlib.sha256()
    h.update(encoder_name.encode())
    for path, items in groups:
        h.update(json.dumps([str(path), [[i, [float(v) for v in b]] for i, b in items]]).encode())
    return h.hexdigest()


def build_flight(dets: Path, out_dir: Path, flight: str, encoder: Encoder, *, sealed: Path,
                 survey_id: Optional[str] = None, floor: float = 0.2, detector: str = "",
                 weights: str = "", extras: Optional[Path] = None,
                 new_version: bool = False, survey_roots: Sequence[Path] = (), pose: Optional[Path] = None,
                 gate: float = 4.0, max_gap: int = 1) -> Candidates:
    out_dir = Path(out_dir)
    _refuse_sealed(Path(sealed), flight, survey_id)
    frames = read_detections(Path(dets), floor)
    if extras is not None:
        frames += read_extras(Path(extras))
    frames = resolve_frames(frames, flight, survey_roots)

    items = [c for _, cs in frames for c in cs]
    grouping = None
    if pose is not None:
        items, grouping = _apply_pose(items, Path(pose), gate, max_gap)

    # v2 keeps one log at the top of the flight folder; v1 kept one per class folder
    existing = sorted(out_dir.glob("decisions.jsonl")) + sorted(out_dir.glob("*/decisions.jsonl"))
    if existing:
        if not new_version:
            raise FileExistsError(f"{existing[0]} exists; use --new-version to archive and rebuild")
        _archive(out_dir)

    groups = [(p, [(c.id, c.box) for c in cs]) for p, cs in frames]

    work = out_dir / "_work"
    fp = _fingerprint(groups, encoder.name)
    fp_file = work / "fingerprint.txt"
    if not fp_file.exists() or fp_file.read_text() != fp:
        for f in work.glob("chunk_*.npz"):
            f.unlink()
    work.mkdir(parents=True, exist_ok=True)
    fp_file.write_text(fp)

    ids, tight, context = encode_frames_chunked(groups, encoder, work)
    assert ids == [c.id for c in items]
    cands = write_candidates(out_dir / "candidates.json", Candidates(
        flight=flight, survey_id=survey_id or flight, detector=detector, weights=weights,
        score_floor=floor, encoder=encoder.name, items=tuple(items), grouping=grouping))
    save_embeddings(out_dir / "embeddings.npz", ids, tight, context, encoder.name)
    return cands
