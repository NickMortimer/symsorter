"""Build per-flight review candidates: detections -> candidates.json + embeddings.npz."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import List, Optional, Tuple

from symsorter.outline.survey_lists import SurveyLists
from symsorter.review.contract import Candidate, Candidates, make_id, save_embeddings, write_candidates
from symsorter.review.encode import Encoder, encode_frames_chunked

Frames = List[Tuple[Path, List[Candidate]]]


def _jsonl(path: Path):
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        if ln.strip():
            yield json.loads(ln)


def read_detections(path: Path, floor: float) -> Frames:
    out: Frames = []
    for line_no, rec in enumerate(_jsonl(path)):
        frame = Path(rec["frame"])
        dets = sorted(rec["dets"], key=lambda d: -float(d[4]))  # stable for ties
        items = [
            Candidate(id=make_id(frame.stem, k), frame_stem=frame.stem,
                      box=tuple(float(v) for v in d[:4]), score=float(d[4]),
                      line=line_no, frame_index=len(out))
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


def _archive(out_dir: Path) -> None:
    n = 1
    while (out_dir / f"old_v{n}").exists():
        n += 1
    dest = out_dir / f"old_v{n}"
    dest.mkdir()
    for name in ("candidates.json", "embeddings.npz"):
        if (out_dir / name).exists():
            shutil.move(str(out_dir / name), dest / name)
    for d in sorted(out_dir.iterdir()):
        if d.is_dir() and d.name != dest.name and not d.name.startswith("old_v") and d.name != "_work":
            shutil.move(str(d), dest / d.name)


def _fingerprint(groups, encoder_name: str) -> str:
    h = hashlib.sha256()
    h.update(encoder_name.encode())
    for path, items in groups:
        h.update(json.dumps([str(path), [[i, [float(v) for v in b]] for i, b in items]]).encode())
    return h.hexdigest()


def build_flight(dets: Path, out_dir: Path, flight: str, encoder: Encoder, *, sealed: Path,
                 survey_id: Optional[str] = None, floor: float = 0.2, detector: str = "",
                 weights: str = "", extras: Optional[Path] = None,
                 new_version: bool = False) -> Candidates:
    out_dir = Path(out_dir)
    lists, _ = SurveyLists.from_files(Path(sealed), None, strict=True)
    if lists.status_for_flight(flight) == "sealed":
        raise ValueError(f"flight {flight!r} is sealed; refusing to build candidates")
    existing = sorted(out_dir.glob("*/decisions.jsonl"))
    if existing:
        if not new_version:
            raise FileExistsError(f"{existing[0]} exists; use --new-version to archive and rebuild")
        _archive(out_dir)

    frames = read_detections(Path(dets), floor)
    if extras is not None:
        frames += read_extras(Path(extras))
    items = [c for _, cs in frames for c in cs]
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
        score_floor=floor, encoder=encoder.name, items=tuple(items)))
    save_embeddings(out_dir / "embeddings.npz", ids, tight, context, encoder.name)
    return cands
