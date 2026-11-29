"""Draft turtle outlines with SAM, prompted by each turtle's original ROI box.

Drafts go into a zip of LabelMe JSON (never into the thumb folders) plus ``report.json``.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any, List, Optional

import typer

from symsorter.commands.outline_export_contract import load_denylist
from symsorter.outline.backends import DEFAULT_SAM_MODEL, load_sam_model, sam_polygon
from symsorter.outline.export_labelme import (
    _blank_doc,
    _shape_flags,
    extract_polygons,
    labelme_path_for_thumb,
    load_labelme_json,
)
from symsorter.outline.filename import parse_thumb_filename
from symsorter.outline.frame_index import FrameIndex
from symsorter.outline.frames import RoiIndex, iter_flat_thumbs
from symsorter.outline.sam_drafts import draft_eligibility, plan_prompts, thumb_matches_frame
from symsorter.outline.survey_lists import SurveyLists, blocked

COUNT_KEYS = (
    "drafted", "polygons", "extra_turtles", "neighbour_cut", "sealed", "dropped",
    "already_outlined", "no_roi_row", "no_frame", "ambiguous_frame", "window_mismatch",
    "sam_failed",
)


def _kept_shapes(json_path: Path) -> list[dict[str, Any]]:
    """Existing shapes of a thumb's JSON, minus turtle polygons (replaced by the drafts)."""
    data = load_labelme_json(json_path)
    shapes = data.get("shapes") if data else None
    if not isinstance(shapes, list):
        return []
    return [
        s for s in shapes
        if not (isinstance(s, dict) and s.get("shape_type") in (None, "polygon")
                and (s.get("label") or "turtle") == "turtle")
    ]


def run_sam_drafts(
    thumbs: List[Path],
    roi_csv: Path,
    lists: SurveyLists,
    frames: FrameIndex,
    out_zip: Path,
    *,
    model: Any,
    sam_model: str,
    device: Optional[str],
    limit: Optional[int] = None,
    redo: bool = False,
) -> dict[str, Any]:
    """Draft open, unoutlined thumbs into ``out_zip``; return the report dict."""
    folder_names = [Path(f).name for f in thumbs]
    dupes = sorted({n for n in folder_names if folder_names.count(n) > 1})
    if dupes:
        raise typer.BadParameter(
            f"--thumbs folders share the folder name {', '.join(dupes)}; names must be unique"
        )
    roi = RoiIndex.load(Path(roi_csv))
    entries: list[tuple[str, Path]] = []
    for folder, fname in zip(thumbs, folder_names):
        entries.extend((fname, p) for p in iter_flat_thumbs(Path(folder)))
    thumb_names = {p.name for _, p in entries}
    if limit is not None:
        entries = entries[:limit]

    report: dict[str, Any] = {k: 0 for k in COUNT_KEYS}
    report["sam_model"] = sam_model
    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname, thumb in entries:
            row = roi.get(thumb.name)
            if row is None:
                report["no_roi_row"] += 1
                continue
            status = lists.status_for_flight(row.flight)
            if blocked(status):
                report[status] += 1
                continue
            json_path = labelme_path_for_thumb(thumb)
            if draft_eligibility(json_path, redo=redo) != "eligible":
                report["already_outlined"] += 1
                continue
            lookup = frames.find(row.original_stem)
            if lookup.status != "ok" or lookup.path is None:
                report[lookup.status] += 1
                continue
            try:
                frame_wh = frames.size(lookup.path)
                crop, boxes, cut = plan_prompts(row, roi, frame_wh, thumb_names)
                matches = thumb_matches_frame(thumb, lookup.path, crop)
            except Exception:  # noqa: BLE001 - unreadable frame/thumb cannot be verified
                matches = False
            if not matches:
                report["window_mismatch"] += 1
                continue
            try:
                drafts = []
                for pb in boxes:
                    box = [float(v) for v in pb.box]
                    poly = sam_polygon(thumb, model=model, bboxes=list(box),
                                       sam_model=sam_model, device=device)
                    det = parse_thumb_filename(thumb if pb.own else pb.crop_basename).det_index
                    flags = {
                        **poly.flags, "draft": True, "locked": False, "backend": "sam",
                        "source": "roi_box_sam", "det_index": det, "sam_model": sam_model,
                        "prompt_box": box,
                    }
                    drafts.append((pb, poly, flags))
            except Exception:  # noqa: BLE001 - one SAM failure must not abort the batch
                report["sam_failed"] += 1
                continue
            doc = _blank_doc(image_path=thumb.name, image_height=crop.height,
                             image_width=crop.width)
            doc["shapes"] = _kept_shapes(json_path)
            for _, poly, flags in drafts:
                doc["shapes"].append({
                    "label": "turtle",
                    "points": poly.points,
                    "group_id": None,
                    "shape_type": "polygon",
                    "flags": _shape_flags(flags),
                })
            zf.writestr(f"{fname}/{thumb.stem}.json", json.dumps(doc, indent=2))
            report["drafted"] += 1
            report["polygons"] += len(drafts)
            report["extra_turtles"] += sum(1 for pb, _, _ in drafts if not pb.own)
            report["neighbour_cut"] += cut
        zf.writestr("report.json", json.dumps(report, indent=2))
    return report


def outline_sam_drafts_command(
    *,
    thumbs: List[Path],
    roi_csv: Path,
    denylist: Path,
    dropped: Optional[Path],
    frames_list: Path,
    out: Path,
    sam_model: str = DEFAULT_SAM_MODEL,
    device: Optional[str] = None,
    limit: Optional[int] = None,
    redo_drafts: bool = False,
) -> int:
    load_denylist(denylist)  # same errors as outline-export-contract
    try:
        lists, notes = SurveyLists.from_files(denylist, dropped, strict=True)
    except FileNotFoundError as exc:
        raise typer.BadParameter(f"list not found: {exc}") from exc
    for note in notes:
        typer.echo(f"Note: {note}")
    frames = FrameIndex.from_list(Path(frames_list))
    model = load_sam_model(sam_model=sam_model, device=device)
    report = run_sam_drafts(
        thumbs, roi_csv, lists, frames, out,
        model=model, sam_model=sam_model, device=device, limit=limit, redo=redo_drafts,
    )
    typer.echo("Counts: " + ", ".join(f"{k}={v}" for k, v in report.items()))
    return 0
