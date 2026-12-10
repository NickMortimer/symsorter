"""Crop geometry and centre-zoom levels for the review session."""
from __future__ import annotations

from typing import Optional, Tuple

from PIL import Image

CONTEXT_PX = 244
TIGHT_MARGIN = 1.25
TIGHT_MIN = 32
ZOOM_LEVELS = (None, 192, 128, 64)

Rect = Tuple[int, int, int, int]


def _centred(box, side: float) -> Rect:
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return (round(cx - side / 2), round(cy - side / 2),
            round(cx + side / 2), round(cy + side / 2))


def tight_rect(box) -> Rect:
    side = max(float(TIGHT_MIN), TIGHT_MARGIN * max(box[2] - box[0], box[3] - box[1]))
    return _centred(box, side)


def context_rect(box) -> Rect:
    return _centred(box, CONTEXT_PX)


def zoom_rect(level: Optional[int], size: int = CONTEXT_PX) -> Rect:
    """Centre square of the context crop (None -> whole crop)."""
    if level is None:
        return (0, 0, size, size)
    lo = round((size - level) / 2)
    return (lo, lo, lo + level, lo + level)


def crop_pair(img: Image.Image, box) -> Tuple[Image.Image, Image.Image]:
    """(tight, context) RGB crops; areas outside the frame are black."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img.crop(tight_rect(box)), img.crop(context_rect(box))
