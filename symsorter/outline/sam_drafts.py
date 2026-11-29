"""SAM draft planning: which boxes to prompt, eligibility, and the pixel check."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from symsorter.outline.export_labelme import (
    extract_polygons,
    is_polygon_locked,
    load_labelme_json,
)
from symsorter.outline.frames import RoiIndex, RoiRow, crop_window_for_row
from symsorter.outline.mapping import CropWindow

MATCH_MAX_MEAN_DIFF = 10.0


@dataclass(frozen=True)
class PromptBox:
    """A SAM box prompt in thumb pixels."""

    box: tuple[float, float, float, float]
    crop_basename: str
    own: bool


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def plan_prompts(
    row: RoiRow,
    roi: RoiIndex,
    frame_wh: tuple[int, int],
    thumb_names: set[str],
) -> tuple[CropWindow, list[PromptBox], int]:
    """Window, prompt boxes (own first, thumb pixels) and the neighbour_cut count."""
    crop = crop_window_for_row(row, frame_wh)
    w, h = crop.width, crop.height
    own = (
        _clamp(row.x1 - crop.left, 0, w),
        _clamp(row.y1 - crop.top, 0, h),
        _clamp(row.x2 - crop.left, 0, w),
        _clamp(row.y2 - crop.top, 0, h),
    )
    boxes = [PromptBox(own, row.crop_basename, True)]
    neighbour_cut = 0
    for other in roi.same_frame(row.flight, row.original_stem):
        if other.crop_basename == row.crop_basename:
            continue
        if (
            other.x2 <= crop.left
            or other.x1 >= crop.right
            or other.y2 <= crop.top
            or other.y1 >= crop.bottom
        ):
            continue
        if other.crop_basename in thumb_names:
            continue
        if (
            other.x1 >= crop.left
            and other.y1 >= crop.top
            and other.x2 <= crop.right
            and other.y2 <= crop.bottom
        ):
            box = (
                other.x1 - crop.left,
                other.y1 - crop.top,
                other.x2 - crop.left,
                other.y2 - crop.top,
            )
            boxes.append(PromptBox(box, other.crop_basename, False))
        else:
            neighbour_cut += 1
    return crop, boxes, neighbour_cut


def _is_untouched_sam_draft(poly: dict) -> bool:
    flags = poly.get("flags") if isinstance(poly, dict) else None
    if not isinstance(flags, dict):
        return False
    return (
        not is_polygon_locked(poly)
        and flags.get("source") == "roi_box_sam"
        and not flags.get("edited")
    )


def draft_eligibility(json_path: Path, *, redo: bool) -> str:
    """``eligible``, ``already_outlined`` or ``unreadable`` for a thumb's sidecar JSON.

    A missing file is eligible; a file that exists but is not a JSON object is
    ``unreadable`` (never overwritten). With ``redo`` only untouched SAM drafts
    (unlocked, ``source == roi_box_sam``, not ``edited``) are eligible.
    """
    json_path = Path(json_path)
    data = load_labelme_json(json_path)
    if data is None:
        return "unreadable" if json_path.exists() else "eligible"
    polygons = extract_polygons(data, label="turtle")
    if not polygons:
        return "eligible"
    if redo and all(_is_untouched_sam_draft(p) for p in polygons):
        return "eligible"
    return "already_outlined"


def thumb_matches_frame(
    thumb_path: Path,
    frame_path: Path,
    crop: CropWindow,
    *,
    max_mean_diff: float = MATCH_MAX_MEAN_DIFF,
) -> bool:
    """True when the thumb is the frame cropped at ``crop`` (greyscale mean abs diff)."""
    with Image.open(thumb_path) as thumb_img, Image.open(frame_path) as frame_img:
        thumb = thumb_img.convert("L")
        piece = frame_img.crop((crop.left, crop.top, crop.right, crop.bottom)).convert("L")
    if thumb.size != piece.size:
        return False
    diff = np.abs(np.asarray(thumb, dtype=np.int16) - np.asarray(piece, dtype=np.int16))
    return float(diff.mean()) <= max_mean_diff
