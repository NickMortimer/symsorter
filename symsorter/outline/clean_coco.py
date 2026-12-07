"""Assemble COCO from locked polygons in a LAKE review folder.

Full-frame coordinates are thumb points plus ``crop_left_top``. A polygon
is included only when ``is_polygon_locked`` is true. Every frame image in
the survey directory is a COCO image. Its id is the integer frame-number
suffix of the file name. Width and height come from the sibling labelme
JSON, so the survey JPEGs are not decoded. Running the writer again
overwrites the output file.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from symsorter.outline.export_labelme import (
    OUTLINE_LABELS,
    extract_polygons,
    is_polygon_locked,
    load_labelme_json,
)
from symsorter.outline.review_folder import MAP_NAME

# Category id is the 1-based index in this order.
CATEGORIES = (
    "turtle_deep",
    "turtle_surface",
    "human",
    "ray",
    "dugong",
    "shark",
    "fish_school",
)

# Survey frames are the ``.JPG`` stills. Plots and tables in the same
# directory are not frames.
_FRAME_SUFFIX = ".JPG"


def frame_number(file_name: str) -> int:
    """Integer frame suffix: ``DJIP4_..._0001.JPG`` → ``1``."""
    return int(Path(file_name).stem.rsplit("_", 1)[-1])


def _category_ids() -> dict[str, int]:
    return {name: index + 1 for index, name in enumerate(CATEGORIES)}


def _frame_images(survey_dir: Path) -> list[str]:
    names: list[str] = []
    for path in Path(survey_dir).iterdir():
        if path.is_file() and path.suffix == _FRAME_SUFFIX:
            names.append(path.name)
    names.sort(key=lambda name: (frame_number(name), name))
    return names


def _image_size(survey_dir: Path, file_name: str) -> tuple[int, int]:
    """Width and height from the sibling labelme JSON, else ``(0, 0)``."""
    sibling = Path(survey_dir) / Path(file_name).with_suffix(".json")
    data = load_labelme_json(sibling)
    if not data:
        return (0, 0)
    try:
        width = int(data.get("imageWidth") or 0)
        height = int(data.get("imageHeight") or 0)
    except (TypeError, ValueError):
        return (0, 0)
    return (width, height)


def _full_frame_points(
    points: list[list[float]], origin: list[Any]
) -> list[list[float]]:
    """Thumb points shifted by ``crop_left_top``."""
    left, top = float(origin[0]), float(origin[1])
    return [[float(pt[0]) + left, float(pt[1]) + top] for pt in points]


def _bbox_and_area(points: list[list[float]]) -> tuple[list[float], float]:
    """Axis-aligned COCO box ``[x, y, width, height]`` and its area."""
    xs = [pt[0] for pt in points]
    ys = [pt[1] for pt in points]
    x = min(xs)
    y = min(ys)
    width = max(xs) - x
    height = max(ys) - y
    return [x, y, width, height], width * height


def _segmentation(points: list[list[float]]) -> list[list[float]]:
    flat: list[float] = []
    for x, y in points:
        flat.extend((x, y))
    return [flat]


def _category_name(
    poly: dict[str, Any], entry: dict[str, Any], known: dict[str, int]
) -> str | None:
    """Polygon label when it is a COCO category, else the map category."""
    label = poly.get("label")
    if isinstance(label, str) and label in known:
        return label
    category = entry.get("category")
    if isinstance(category, str) and category in known:
        return category
    return None


def _annotations(
    review_dir: Path,
    image_ids: dict[str, int],
    category_ids: dict[str, int],
) -> list[dict[str, Any]]:
    map_path = Path(review_dir) / MAP_NAME
    if not map_path.is_file():
        return []
    document = json.loads(map_path.read_text(encoding="utf-8"))
    annotations: list[dict[str, Any]] = []
    next_id = 1
    for entry in document.get("entries") or []:
        if not isinstance(entry, dict):
            continue
        source = entry.get("source_frame")
        thumb = entry.get("thumb_file")
        if not isinstance(source, str) or source not in image_ids:
            continue
        if not isinstance(thumb, str):
            continue
        origin = entry.get("crop_left_top") or [0, 0]
        if not isinstance(origin, (list, tuple)) or len(origin) < 2:
            continue
        sibling = Path(review_dir) / Path(thumb).with_suffix(".json")
        polygons = extract_polygons(
            load_labelme_json(sibling), labels=OUTLINE_LABELS
        )
        for poly in polygons:
            if not is_polygon_locked(poly):
                continue
            name = _category_name(poly, entry, category_ids)
            if name is None:
                continue
            points = _full_frame_points(poly["points"], list(origin))
            bbox, area = _bbox_and_area(points)
            annotations.append(
                {
                    "id": next_id,
                    "image_id": image_ids[source],
                    "category_id": category_ids[name],
                    "bbox": bbox,
                    "area": area,
                    "iscrowd": 0,
                    "segmentation": _segmentation(points),
                }
            )
            next_id += 1
    return annotations


def build_clean_coco(survey_dir: Path, review_dir: Path) -> dict[str, Any]:
    """COCO dict for every survey frame and each locked review polygon.

    A frame with nothing locked is still an image and has no annotations.
    """
    category_ids = _category_ids()
    images: list[dict[str, Any]] = []
    image_ids: dict[str, int] = {}
    for file_name in _frame_images(survey_dir):
        image_id = frame_number(file_name)
        width, height = _image_size(survey_dir, file_name)
        images.append(
            {
                "id": image_id,
                "file_name": file_name,
                "width": width,
                "height": height,
            }
        )
        image_ids[file_name] = image_id
    return {
        "categories": [
            {"id": category_ids[name], "name": name} for name in CATEGORIES
        ],
        "images": images,
        "annotations": _annotations(review_dir, image_ids, category_ids),
    }


def write_clean_coco(
    survey_dir: Path, review_dir: Path, out_path: Path
) -> Path:
    """Write the COCO dict to ``out_path``, replacing any previous file."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    document = build_clean_coco(survey_dir, review_dir)
    payload = json.dumps(document, indent=2) + "\n"
    out_path.write_text(payload, encoding="utf-8")
    return out_path
