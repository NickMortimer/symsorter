"""Tests for grid/viewer polygon overlay helpers."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QApplication

from symsorter.outline.overlay import (
    apply_outline_overlay_if_present,
    load_polygons_for_thumb,
)


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_load_and_draw_outline_on_scaled_thumb(tmp_path: Path) -> None:
    _ensure_qapp()
    thumb = tmp_path / "thumb.jpg"
    Image.new("RGB", (224, 224), color=(40, 50, 60)).save(thumb)
    ann = {
        "shapes": [
            {
                "label": "turtle",
                "shape_type": "polygon",
                "points": [[10, 10], [200, 10], [200, 200], [10, 200]],
                "flags": {"backend": "sam", "draft": True},
            }
        ],
        "imageHeight": 224,
        "imageWidth": 224,
    }
    thumb.with_suffix(".json").write_text(json.dumps(ann), encoding="utf-8")

    polys = load_polygons_for_thumb(thumb)
    assert len(polys) == 1

    raw = QPixmap(str(thumb))
    scaled = raw.scaled(128, 128)
    overlaid = apply_outline_overlay_if_present(
        scaled,
        thumb,
        source_width=224,
        source_height=224,
        outline_only=True,
    )
    assert not overlaid.isNull()
    assert overlaid.width() == 128
    # Drawing should produce a distinct pixmap copy
    assert overlaid.cacheKey() != scaled.cacheKey() or overlaid is not scaled


def test_measurement_lines_do_not_count_as_polygons(tmp_path: Path) -> None:
    thumb = tmp_path / "meas.jpg"
    Image.new("RGB", (224, 224), color=(1, 2, 3)).save(thumb)
    ann = {
        "shapes": [
            {
                "label": "turtle_length",
                "shape_type": "line",
                "points": [[10, 10], [200, 10]],
            }
        ]
    }
    thumb.with_suffix(".json").write_text(json.dumps(ann), encoding="utf-8")
    assert load_polygons_for_thumb(thumb) == []


def _square(cx: float, cy: float, half: float = 10.0) -> dict:
    return {
        "label": "turtle",
        "points": [[cx - half, cy - half], [cx + half, cy - half], [cx + half, cy + half], [cx - half, cy + half]],
    }


def test_judged_polygon_is_the_one_over_the_thumb_centre() -> None:
    from symsorter.outline.overlay import judged_polygon

    neighbour, judged = _square(40, 40), _square(112, 112)
    assert judged_polygon([neighbour, judged], 224, 224) == [judged]


def test_judged_polygon_falls_back_to_the_nearest_centroid() -> None:
    from symsorter.outline.overlay import judged_polygon

    far, near = _square(30, 30), _square(140, 130)
    assert judged_polygon([far, near], 224, 224) == [near]
    assert judged_polygon([far], 224, 224) == [far]
    assert judged_polygon([], 224, 224) == []


def test_is_detection_thumb_only_for_square_224() -> None:
    from symsorter.outline.overlay import is_detection_thumb

    assert is_detection_thumb(224, 224)
    assert not is_detection_thumb(5472, 3648)
    assert not is_detection_thumb(224, 200)


def _write_two_turtle_thumb(tmp_path: Path, size: tuple[int, int]) -> Path:
    thumb = tmp_path / "thumb.jpg"
    Image.new("RGB", size, color=(0, 0, 0)).save(thumb)
    ann = {
        "shapes": [
            dict(_square(40, 40, 20), shape_type="polygon", flags={}),
            dict(_square(112, 112, 20), shape_type="polygon", flags={}),
        ],
        "imageHeight": size[1],
        "imageWidth": size[0],
    }
    thumb.with_suffix(".json").write_text(json.dumps(ann), encoding="utf-8")
    return thumb


def _lit(pixmap: QPixmap, x: int, y: int) -> bool:
    c = pixmap.toImage().pixelColor(x, y)
    return c.red() + c.green() + c.blue() > 60


def test_judged_only_draws_one_outline_of_two(tmp_path: Path) -> None:
    _ensure_qapp()
    thumb = _write_two_turtle_thumb(tmp_path, (224, 224))
    pm = QPixmap(str(thumb))
    both = apply_outline_overlay_if_present(pm, thumb, source_width=224, source_height=224)
    one = apply_outline_overlay_if_present(
        pm, thumb, source_width=224, source_height=224, judged_only=True
    )
    assert _lit(both, 40, 20) and _lit(both, 112, 92)  # top edges of both squares
    assert not _lit(one, 40, 20)
    assert _lit(one, 112, 92)


def test_grid_icon_shows_only_the_judged_turtle_on_a_detection_thumb(tmp_path: Path) -> None:
    _ensure_qapp()
    from symsorter.core.image_worker import Master, icon_from_master

    thumb = _write_two_turtle_thumb(tmp_path, (224, 224))
    master = Master(QPixmap(str(thumb)).toImage(), 224, 224, None)
    pm = icon_from_master(master, 224, thumb, overlay=True).pixmap(224, 224)
    assert not _lit(pm, 40, 20)
    assert _lit(pm, 112, 92)


def test_grid_icon_keeps_every_outline_on_a_whole_image(tmp_path: Path) -> None:
    _ensure_qapp()
    from symsorter.core.image_worker import Master, icon_from_master

    thumb = _write_two_turtle_thumb(tmp_path, (448, 224))
    master = Master(QPixmap(str(thumb)).toImage(), 448, 224, None)
    pm = icon_from_master(master, 448, thumb, overlay=True).pixmap(448, 224)
    assert _lit(pm, 40, 20) and _lit(pm, 112, 92)
