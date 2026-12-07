"""Select LAKE review marks and place each circle's square on a 224 px crop.

Turtle labels come from the SymSorter review. ``not_turtle`` and ``unsure``
are dropped. ``human``, ``ray``, ``dugong``, ``shark``, and ``fish_school``
circles that are not in that review are kept as labeled. ``done`` and any
shape that is not a circle are skipped. The crop is 224 px at native
resolution, centred on the circle centre, and shifted so the window stays
inside the frame. Polygon corners are the circle's bounding square in thumb
pixels (full-frame corner minus ``crop_left_top``).
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from symsorter.outline.export_labelme import build_labelme_dict, write_labelme_json

CROP_SIZE = 224
# SymSorter class order. Ids in classifications.json are this index.
CLASS_NAMES = (
    "turtle_deep",
    "turtle_surface",
    "human",
    "ray",
    "dugong",
    "shark",
    "fish_school",
)
_KEEP_REVIEW = frozenset({"turtle_deep", "turtle_surface"})
_DIRECT_LABELS = frozenset({"human", "ray", "dugong", "shark", "fish_school"})
_SKIP_JSON_NAMES = frozenset({"classifications.json", "symsorter_prepare_map.json"})
MAP_NAME = "symsorter_prepare_map.json"


def circle_radius(points: list[Any]) -> float:
    """Distance from ``points[0]`` (centre) to ``points[1]``."""
    cx, cy = float(points[0][0]), float(points[0][1])
    return math.hypot(float(points[1][0]) - cx, float(points[1][1]) - cy)


def bounding_square(cx: float, cy: float, radius: float) -> list[list[float]]:
    """Four corners of the square that bounds the circle: TL, TR, BR, BL."""
    return [
        [cx - radius, cy - radius],
        [cx + radius, cy - radius],
        [cx + radius, cy + radius],
        [cx - radius, cy + radius],
    ]


def crop_origin(
    cx: float,
    cy: float,
    width: int,
    height: int,
    size: int = CROP_SIZE,
) -> tuple[int, int]:
    """Top-left of a ``size`` window centred on ``(cx, cy)``, clamped to the frame."""
    left = int(round(cx - size / 2.0))
    top = int(round(cy - size / 2.0))
    max_left = max(0, int(width) - size)
    max_top = max(0, int(height) - size)
    return (min(max(0, left), max_left), min(max(0, top), max_top))


def thumb_points(points: list[Any], origin: tuple[int, int]) -> list[list[float]]:
    """Bounding-square corners in thumb pixels."""
    left, top = origin
    cx, cy = float(points[0][0]), float(points[0][1])
    radius = circle_radius(points)
    return [[x - left, y - top] for x, y in bounding_square(cx, cy, radius)]


def select_frame_marks(
    data: dict[str, Any],
    *,
    source_json_rel: str,
    reviewed: dict[int, str],
) -> list[dict[str, Any]]:
    """Kept marks on one labelme document.

    ``reviewed`` maps a shape index to the review category name. A reviewed
    ``turtle_deep`` or ``turtle_surface`` replaces the labelme label. Any
    other reviewed name (including ``not_turtle`` and ``unsure``) drops the
    mark. Circles that are not in the review are kept only for the direct
    labels.
    """
    width = int(data.get("imageWidth") or 0)
    height = int(data.get("imageHeight") or 0)
    image_path = data.get("imagePath")
    source_frame = Path(str(image_path)).name if image_path else Path(source_json_rel).name
    stem = Path(source_json_rel).stem
    marks: list[dict[str, Any]] = []
    for index, shape in enumerate(data.get("shapes") or []):
        if not isinstance(shape, dict):
            continue
        label = shape.get("label")
        if label == "done" or shape.get("shape_type") != "circle":
            continue
        pts = shape.get("points") or []
        if not isinstance(pts, list) or len(pts) < 2:
            continue
        if index in reviewed:
            category = reviewed[index]
            if category not in _KEEP_REVIEW:
                continue
        elif label not in _DIRECT_LABELS:
            continue
        else:
            category = str(label)
        cx, cy = float(pts[0][0]), float(pts[0][1])
        origin = crop_origin(cx, cy, width, height)
        marks.append(
            {
                "category": category,
                "shape_index": index,
                "source_frame": source_frame,
                "source_json_rel": source_json_rel,
                "thumb_file": f"{stem}__roi_{index:04d}.jpg",
                "crop_left_top": [origin[0], origin[1]],
                "points": thumb_points(pts, origin),
            }
        )
    return marks


def load_review_index(review_dir: Path) -> dict[tuple[str, int], str]:
    """``(source_json_rel, shape_index)`` → reviewed category name."""
    review_dir = Path(review_dir)
    classifications = json.loads((review_dir / "classifications.json").read_text(encoding="utf-8"))
    prepare_map = json.loads((review_dir / MAP_NAME).read_text(encoding="utf-8"))
    id_to_name = {
        int(cat["id"]): str(cat.get("name") or "")
        for cat in classifications.get("categories") or []
        if "id" in cat
    }
    image_id_to_file = {
        int(image["id"]): str(image.get("file_name") or "")
        for image in classifications.get("images") or []
        if "id" in image
    }
    file_to_category: dict[str, str] = {}
    for ann in classifications.get("annotations") or []:
        fname = image_id_to_file.get(int(ann["image_id"]))
        if not fname:
            continue
        name = ann.get("category_name") or id_to_name.get(int(ann["category_id"]))
        if name:
            file_to_category[fname] = str(name)
    index: dict[tuple[str, int], str] = {}
    for entry in prepare_map.get("entries") or []:
        rel = entry.get("source_json_rel")
        thumb = entry.get("thumb_file")
        if not isinstance(rel, str) or thumb not in file_to_category:
            continue
        index[(rel, int(entry["shape_index"]))] = file_to_category[thumb]
    return index


def _labelme_files(survey_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in Path(survey_dir).glob("*.json")
        if path.name not in _SKIP_JSON_NAMES
    )


def _reviewed_for(index: dict[tuple[str, int], str], rel: str) -> dict[int, str]:
    reviewed: dict[int, str] = {}
    for (source_rel, shape_index), category in index.items():
        if source_rel == rel or Path(source_rel).name == rel:
            reviewed[shape_index] = category
    return reviewed


def count_review_marks(survey_dir: Path, review_dir: Path) -> dict[str, int]:
    """Count kept categories from labelme JSON and the review. Does not open images."""
    index = load_review_index(review_dir)
    counts: Counter[str] = Counter()
    for path in _labelme_files(survey_dir):
        rel = path.name
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            continue
        for mark in select_frame_marks(data, source_json_rel=rel, reviewed=_reviewed_for(index, rel)):
            counts[mark["category"]] += 1
    return dict(counts)


def _resolve_image(json_path: Path, data: dict[str, Any]) -> Path | None:
    image_path = data.get("imagePath")
    if isinstance(image_path, str) and image_path.strip():
        candidate = Path(image_path)
        if not candidate.is_absolute():
            candidate = json_path.parent / candidate
        if candidate.is_file():
            return candidate
    for ext in (".JPG", ".jpg", ".jpeg", ".png"):
        candidate = json_path.with_suffix(ext)
        if candidate.is_file():
            return candidate
    return None


def classifications_document(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """SymSorter classifications for the written thumbs, one class per box."""
    categories = [
        {
            "id": index,
            "name": name,
            "supercategory": "object",
            "description": "",
            "keystroke": str(index + 1),
        }
        for index, name in enumerate(CLASS_NAMES)
    ]
    class_ids = {name: index for index, name in enumerate(CLASS_NAMES)}
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    for image_id, entry in enumerate(entries):
        name = str(entry["category"])
        images.append(
            {
                "id": image_id,
                "file_name": entry["thumb_file"],
                "width": CROP_SIZE,
                "height": CROP_SIZE,
                "license": 1,
                "date_captured": "",
                "hidden": False,
            }
        )
        annotations.append(
            {
                "id": image_id,
                "image_id": image_id,
                "category_id": class_ids[name],
                "category_name": name,
                "bbox": [0, 0, CROP_SIZE, CROP_SIZE],
                "area": CROP_SIZE * CROP_SIZE,
                "iscrowd": 0,
                "segmentation": [],
            }
        )
    return {
        "info": {
            "description": "SymSorter Image Classifications",
            "version": "2.0",
            "contributor": "SymSorter",
        },
        "licenses": [{"id": 1, "name": "Unknown", "url": ""}],
        "categories": categories,
        "images": images,
        "annotations": annotations,
    }


def write_review_folder(survey_dir: Path, review_dir: Path, out_dir: Path) -> Path:
    """Write thumbs, unlocked polygons, the map, and classifications.json."""
    from PIL import Image

    survey_dir = Path(survey_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index = load_review_index(review_dir)
    entries: list[dict[str, Any]] = []
    for path in _labelme_files(survey_dir):
        rel = path.name
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            continue
        marks = select_frame_marks(data, source_json_rel=rel, reviewed=_reviewed_for(index, rel))
        if not marks:
            continue
        image_path = _resolve_image(path, data)
        if image_path is None:
            raise FileNotFoundError(f"No image for {path}")
        with Image.open(image_path) as image:
            rgb = image.convert("RGB")
            for mark in marks:
                left, top = mark["crop_left_top"]
                crop = rgb.crop((left, top, left + CROP_SIZE, top + CROP_SIZE))
                thumb_path = out_dir / mark["thumb_file"]
                crop.save(thumb_path, format="JPEG", quality=95)
                doc = build_labelme_dict(
                    image_path=mark["thumb_file"],
                    image_height=CROP_SIZE,
                    image_width=CROP_SIZE,
                    points=mark["points"],
                    label=mark["category"],
                )
                write_labelme_json(thumb_path.with_suffix(".json"), doc, overwrite=True)
                entries.append(
                    {
                        "thumb_file": mark["thumb_file"],
                        "source_frame": mark["source_frame"],
                        "shape_index": mark["shape_index"],
                        "category": mark["category"],
                        "crop_left_top": mark["crop_left_top"],
                    }
                )
    map_path = out_dir / MAP_NAME
    map_path.write_text(json.dumps({"entries": entries}, indent=2) + "\n", encoding="utf-8")
    (out_dir / "classifications.json").write_text(
        json.dumps(classifications_document(entries), indent=2) + "\n",
        encoding="utf-8",
    )
    return map_path
