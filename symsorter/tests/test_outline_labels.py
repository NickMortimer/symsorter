"""Outline load, overlay, Shift+W, and save share the eight LAKE labels."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from PySide6.QtWidgets import QApplication

from symsorter.image_browser import ImageBrowser
from symsorter.outline.export_labelme import (
    extract_polygons,
    load_labelme_json,
    outline_work_status,
)
from symsorter.outline.overlay import load_polygons_for_thumb
from symsorter.ui.frame_settings import FrameSettings
from symsorter.ui.outline_dialog import OutlineViewerDialog

OUTLINE_LABELS = (
    "turtle",
    "turtle_deep",
    "turtle_surface",
    "human",
    "ray",
    "dugong",
    "shark",
    "fish_school",
)
_SQUARE = [[10.0, 10.0], [80.0, 10.0], [80.0, 80.0], [10.0, 80.0]]


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _square(n: float = 0.0) -> list[list[float]]:
    return [[x + n, y] for x, y in _SQUARE]


def _write_thumb(folder: Path, name: str, shapes: list[dict]) -> Path:
    thumb = folder / name
    Image.new("RGB", (224, 224), color=(10, 20, 30)).save(thumb)
    if shapes:
        thumb.with_suffix(".json").write_text(
            json.dumps(
                {
                    "shapes": shapes,
                    "imagePath": name,
                    "imageHeight": 224,
                    "imageWidth": 224,
                }
            ),
            encoding="utf-8",
        )
    return thumb


def _polygon(label: str, *, points: list[list[float]] | None = None, locked: bool = False) -> dict:
    flags: dict = {"draft": not locked}
    if locked:
        flags.update(locked=True, quality="good", draft=False)
    return {
        "label": label,
        "shape_type": "polygon",
        "points": points or _square(),
        "flags": flags,
    }


def _dialog(thumb: Path) -> OutlineViewerDialog:
    _ensure_qapp()
    return OutlineViewerDialog(
        None,
        entries=[(thumb, thumb.name)],
        frame_settings=FrameSettings(),
    )


class _Grid:
    """Enough of ImageBrowser for Shift+W without building the window."""

    def __init__(self, folder: Path, names: list[str]) -> None:
        self.folder = str(folder)
        self.image_files = list(names)
        self.current_sort_mode = None
        self.rebuilt = False

    def rebuild_model_after_sort(self) -> None:
        self.rebuilt = True

    def statusBar(self) -> _Grid:
        return self

    def showMessage(self, *_args: object, **_kwargs: object) -> None:
        return None


def _sort_names(folder: Path, names: list[str]) -> list[str]:
    grid = _Grid(folder, names)
    ImageBrowser.sort_by_outline_needs_work(grid)
    assert grid.current_sort_mode == "outline_needs_work"
    assert grid.rebuilt is True
    return grid.image_files


def test_turtle_only_thumb_loads_and_sorts_the_same(tmp_path: Path) -> None:
    unlocked = _write_thumb(tmp_path, "a_turtle.jpg", [_polygon("turtle")])
    locked = _write_thumb(
        tmp_path, "m_locked.jpg", [_polygon("turtle", points=_square(20), locked=True)]
    )
    empty = _write_thumb(tmp_path, "z_empty.jpg", [])

    loaded = load_polygons_for_thumb(unlocked)
    assert [p["label"] for p in loaded] == ["turtle"]
    assert outline_work_status(unlocked.with_suffix(".json")) == "needs_work"
    assert outline_work_status(locked.with_suffix(".json")) == "done"
    assert outline_work_status(empty.with_suffix(".json")) == "empty"

    dlg = _dialog(unlocked)
    assert [p["label"] for p in dlg._polygons] == ["turtle"]
    dlg.close()

    assert _sort_names(tmp_path, ["m_locked.jpg", "a_turtle.jpg", "z_empty.jpg"]) == [
        "z_empty.jpg",
        "a_turtle.jpg",
        "m_locked.jpg",
    ]


def test_outline_labels_load_overlay_and_work_status(tmp_path: Path) -> None:
    shapes = [_polygon(label, points=_square(float(i))) for i, label in enumerate(OUTLINE_LABELS)]
    shapes.append(_polygon("boat", points=_square(90)))
    shapes.append(
        {
            "label": "turtle_length",
            "shape_type": "line",
            "points": [[0, 0], [10, 0]],
        }
    )
    mixed = _write_thumb(tmp_path, "mixed.jpg", shapes)
    data = load_labelme_json(mixed.with_suffix(".json"))

    assert [p["label"] for p in extract_polygons(data)] == ["turtle"]
    assert [p["label"] for p in load_polygons_for_thumb(mixed)] == list(OUTLINE_LABELS)
    dlg = _dialog(mixed)
    assert [p["label"] for p in dlg._polygons] == list(OUTLINE_LABELS)
    dlg.close()
    assert outline_work_status(mixed.with_suffix(".json")) == "needs_work"

    human = _write_thumb(tmp_path, "human_locked.jpg", [_polygon("human", locked=True)])
    shark = _write_thumb(tmp_path, "shark.jpg", [_polygon("shark")])
    boat = _write_thumb(tmp_path, "boat.jpg", [_polygon("boat")])
    assert outline_work_status(human.with_suffix(".json")) == "done"
    assert outline_work_status(shark.with_suffix(".json")) == "needs_work"
    assert outline_work_status(boat.with_suffix(".json")) == "empty"
    assert load_polygons_for_thumb(boat) == []

    assert _sort_names(
        tmp_path, ["human_locked.jpg", "shark.jpg", "boat.jpg", "mixed.jpg"]
    ) == [
        "boat.jpg",
        "mixed.jpg",
        "shark.jpg",
        "human_locked.jpg",
    ]


def test_save_turtle_deep_polygon_keeps_label(tmp_path: Path) -> None:
    thumb = _write_thumb(
        tmp_path,
        "deep.jpg",
        [
            _polygon("turtle_deep"),
            _polygon("turtle", points=_square(40)),
            {
                "label": "turtle_length",
                "shape_type": "line",
                "points": [[1, 1], [20, 1]],
            },
        ],
    )
    dlg = _dialog(thumb)
    labels = [p["label"] for p in dlg._polygons]
    assert labels == ["turtle_deep", "turtle"]
    deep = next(p for p in dlg._polygons if p["label"] == "turtle_deep")
    deep["points"] = _square(5)
    dlg._polygons = [deep]
    assert dlg.save_current() is True
    dlg.close()

    saved = json.loads(thumb.with_suffix(".json").read_text(encoding="utf-8"))["shapes"]
    polygons = [s for s in saved if s.get("shape_type") == "polygon"]
    assert [s["label"] for s in polygons] == ["turtle_deep"]
    assert polygons[0]["points"] == _square(5)
    assert [s["label"] for s in saved if s.get("shape_type") == "line"] == ["turtle_length"]
    assert all(s.get("label") != "turtle" for s in saved)
