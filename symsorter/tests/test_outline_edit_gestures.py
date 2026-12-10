"""Grid hold-K lock and outline viewer move / Shift+B replace gestures."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent, QPixmap, QShortcut, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import QApplication, QListView, QMessageBox, QWidget

from symsorter.outline.export_labelme import (
    OUTLINE_LABELS,
    extract_polygons,
    is_polygon_locked,
    load_labelme_json,
)
from symsorter.ui.grid_outline_prompt import GridOutlinePromptFilter
from symsorter.ui.outline_dialog import OutlineCanvas, OutlineViewerDialog

_SQUARE = [[40.0, 40.0], [180.0, 40.0], [180.0, 180.0], [40.0, 180.0]]


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _thumb(tmp_path: Path, name: str = "051_DJIP4_RGB_AU_GRAV_20221023T064910_0723_det_10_turtle_3_224px.jpg") -> Path:
    thumb = tmp_path / name
    Image.new("RGB", (224, 224), color=(10, 20, 30)).save(thumb)
    return thumb


def _write_shapes(thumb: Path, shapes: list[dict]) -> None:
    thumb.with_suffix(".json").write_text(
        json.dumps(
            {
                "version": "5.0.1",
                "flags": {},
                "shapes": shapes,
                "imagePath": thumb.name,
                "imageData": None,
                "imageHeight": 224,
                "imageWidth": 224,
            }
        ),
        encoding="utf-8",
    )


def _poly(label: str, points: list[list[float]] | None = None, **flags) -> dict:
    return {
        "label": label,
        "shape_type": "polygon",
        "points": points or [list(p) for p in _SQUARE],
        "flags": flags,
    }


def _shape_deltas(points: list[list[float]]) -> list[tuple[float, float]]:
    x0, y0 = points[0]
    return [(p[0] - x0, p[1] - y0) for p in points]


def _widget(canvas: OutlineCanvas, ix: float, iy: float) -> QPointF:
    return QPointF(canvas._ox + ix * canvas._zoom, canvas._oy + iy * canvas._zoom)


def _mouse(kind: QEvent.Type, pos: QPointF, button: Qt.MouseButton, buttons: Qt.MouseButton, mods=Qt.NoModifier) -> QMouseEvent:
    return QMouseEvent(kind, pos, button, buttons, mods)


def _canvas(tmp_path: Path, polygons: list[dict], selected: int | None = 0) -> OutlineCanvas:
    _ensure_qapp()
    thumb = _thumb(tmp_path, "t.jpg")
    canvas = OutlineCanvas()
    canvas.resize(400, 400)
    canvas.set_mode("edit")
    canvas.set_scene(
        QPixmap(str(thumb)),
        polygons,
        selected_index=selected,
        image_width=224,
        image_height=224,
        refit=True,
    )
    return canvas


class _Browser(QWidget):
    def __init__(self, folder: str, view: QListView):
        super().__init__()
        self.folder = folder
        self.view = view
        self.icon_size = 128
        self.crop_size = None
        self.refreshed: list[str] = []
        self.messages: list[str] = []

    def refresh_outline_icon(self, filename: str) -> None:
        self.refreshed.append(filename)

    def statusBar(self):
        return self

    def showMessage(self, text: str, timeout: int = 0) -> None:
        self.messages.append(text)


def _grid(tmp_path: Path, thumb: Path) -> tuple[_Browser, GridOutlinePromptFilter, QPointF]:
    _ensure_qapp()
    view = QListView()
    model = QStandardItemModel(view)
    item = QStandardItem(thumb.name)
    item.setData(thumb.name, Qt.UserRole)
    model.appendRow(item)
    view.setModel(model)
    view.setViewMode(QListView.IconMode)
    view.setIconSize(view.iconSize())
    view.resize(480, 360)
    view.show()
    QApplication.processEvents()
    rect = view.visualRect(model.index(0, 0))
    browser = _Browser(str(tmp_path), view)
    filt = GridOutlinePromptFilter(browser)
    filt.mode = "off"
    return browser, filt, QPointF(rect.center())


def test_translate_polygon_points_moves_every_point_same_delta() -> None:
    from symsorter.outline.edit_geom import translate_polygon_points

    pts = [[0.0, 0.0], [10.0, 0.0], [10.0, 4.0], [2.0, 7.0]]
    moved = translate_polygon_points(pts, 3.5, -2.0)
    assert moved == [[3.5, -2.0], [13.5, -2.0], [13.5, 2.0], [5.5, 5.0]]
    assert _shape_deltas(moved) == _shape_deltas(pts)
    assert pts[0] == [0.0, 0.0]


def test_edit_drag_inside_polygon_translates_every_point(tmp_path: Path) -> None:
    canvas = _canvas(tmp_path, [_poly("human")])
    before = [list(p) for p in canvas._polygons[0]["points"]]
    canvas._edit_press(110.0, 110.0)
    assert canvas._poly_drag_base is not None
    canvas.mouseMoveEvent(
        _mouse(QEvent.MouseMove, _widget(canvas, 126.0, 118.0), Qt.NoButton, Qt.LeftButton)
    )
    after = canvas._polygons[0]["points"]
    assert _shape_deltas(after) == _shape_deltas(before)
    dx = after[0][0] - before[0][0]
    dy = after[0][1] - before[0][1]
    assert abs(dx - 16.0) < 1.0
    assert abs(dy - 8.0) < 1.0
    assert all(abs(p[0] - b[0] - dx) < 1e-6 and abs(p[1] - b[1] - dy) < 1e-6 for p, b in zip(after, before))
    assert canvas._polygons[0]["label"] == "human"


def test_press_inside_unselected_unlocked_polygon_starts_translate(tmp_path: Path) -> None:
    selected_pts = [[10.0, 10.0], [40.0, 10.0], [40.0, 40.0], [10.0, 40.0]]
    other = [[90.0, 90.0], [160.0, 90.0], [160.0, 160.0], [90.0, 160.0]]
    canvas = _canvas(
        tmp_path,
        [_poly("turtle", points=selected_pts), _poly("human", points=other)],
        selected=0,
    )
    before_other = [list(p) for p in canvas._polygons[1]["points"]]
    before_selected = [list(p) for p in canvas._polygons[0]["points"]]
    canvas._edit_press(120.0, 120.0)
    assert canvas._selected == 1
    assert canvas._drag_vertex is None
    assert canvas._poly_drag_base is not None
    canvas.mouseMoveEvent(
        _mouse(QEvent.MouseMove, _widget(canvas, 130.0, 128.0), Qt.NoButton, Qt.LeftButton)
    )
    moved = canvas._polygons[1]["points"]
    assert _shape_deltas(moved) == _shape_deltas(before_other)
    assert canvas._polygons[0]["points"] == before_selected
    dx = moved[0][0] - before_other[0][0]
    dy = moved[0][1] - before_other[0][1]
    assert abs(dx - 10.0) < 1.0
    assert abs(dy - 8.0) < 1.0
    assert canvas._polygons[1]["label"] == "human"


def test_locked_polygon_is_not_translated(tmp_path: Path) -> None:
    canvas = _canvas(
        tmp_path,
        [_poly("turtle", locked=True, quality="good", draft=False)],
    )
    before = [list(p) for p in canvas._polygons[0]["points"]]
    canvas._edit_press(110.0, 110.0)
    assert canvas._poly_drag_base is None
    canvas.mouseMoveEvent(
        _mouse(QEvent.MouseMove, _widget(canvas, 140.0, 130.0), Qt.NoButton, Qt.LeftButton)
    )
    assert canvas._polygons[0]["points"] == before


def test_corner_drag_resizes_a_box(tmp_path: Path) -> None:
    canvas = _canvas(tmp_path, [_poly("turtle")])
    canvas._edit_press(40.0, 40.0)
    assert canvas._drag_vertex == 0
    assert canvas._box_anchor == [180.0, 180.0]
    canvas.mouseMoveEvent(
        _mouse(QEvent.MouseMove, _widget(canvas, 55.0, 48.0), Qt.NoButton, Qt.LeftButton)
    )
    pts = canvas._polygons[0]["points"]
    assert len(pts) == 4
    assert abs(pts[0][0] - 55.0) < 1.5 and abs(pts[0][1] - 48.0) < 1.5
    assert abs(pts[1][0] - 180.0) < 1.5 and abs(pts[1][1] - pts[0][1]) < 0.1
    assert abs(pts[2][0] - 180.0) < 1.5 and abs(pts[2][1] - 180.0) < 1.5
    assert abs(pts[3][0] - pts[0][0]) < 0.1 and abs(pts[3][1] - 180.0) < 1.5


def test_edge_drag_resizes_one_side_of_a_box(tmp_path: Path) -> None:
    canvas = _canvas(tmp_path, [_poly("turtle")])
    canvas._edit_press(110.0, 40.0)
    assert len(canvas._polygons[0]["points"]) == 4
    assert canvas._box_edge is not None
    assert canvas._drag_vertex is None
    canvas.mouseMoveEvent(
        _mouse(QEvent.MouseMove, _widget(canvas, 110.0, 70.0), Qt.NoButton, Qt.LeftButton)
    )
    pts = canvas._polygons[0]["points"]
    assert len(pts) == 4
    assert abs(pts[0][1] - 70.0) < 1.5
    assert abs(pts[2][1] - 180.0) < 1.5
    assert abs(pts[1][0] - 180.0) < 1.5 and abs(pts[0][0] - 40.0) < 1.5


def test_vertex_drag_moves_only_that_vertex_on_a_polygon(tmp_path: Path) -> None:
    pentagon = [[40.0, 40.0], [120.0, 20.0], [180.0, 80.0], [150.0, 180.0], [30.0, 140.0]]
    canvas = _canvas(tmp_path, [_poly("turtle", points=pentagon)])
    canvas._edit_press(40.0, 40.0)
    assert canvas._drag_vertex == 0
    assert canvas._box_anchor is None
    canvas.mouseMoveEvent(
        _mouse(QEvent.MouseMove, _widget(canvas, 55.0, 48.0), Qt.NoButton, Qt.LeftButton)
    )
    pts = canvas._polygons[0]["points"]
    assert abs(pts[0][0] - 55.0) < 1.0 and abs(pts[0][1] - 48.0) < 1.0
    assert pts[1:] == pentagon[1:]


def test_hold_k_click_locks_every_outline_when_mode_off(tmp_path: Path) -> None:
    thumb = _thumb(tmp_path)
    boat = [[1.0, 1.0], [20.0, 1.0], [20.0, 20.0], [1.0, 20.0]]
    _write_shapes(
        thumb,
        [
            _poly("turtle"),
            _poly("human", points=[[90.0, 90.0], [160.0, 90.0], [160.0, 160.0], [90.0, 160.0]]),
            _poly("dugong", points=[[5.0, 100.0], [40.0, 100.0], [40.0, 140.0], [5.0, 140.0]]),
            _poly("boat", points=boat),
        ],
    )
    browser, filt, pos = _grid(tmp_path, thumb)
    assert filt.mode == "off"
    key = QKeyEvent(QEvent.KeyPress, Qt.Key_K, Qt.NoModifier)
    assert filt.eventFilter(browser.view, key) is False
    loaded = extract_polygons(load_labelme_json(thumb.with_suffix(".json")), labels=OUTLINE_LABELS)
    assert all(not is_polygon_locked(p) for p in loaded)

    click = _mouse(QEvent.MouseButtonPress, pos, Qt.LeftButton, Qt.LeftButton)
    assert filt.eventFilter(browser.view.viewport(), click) is True

    doc = load_labelme_json(thumb.with_suffix(".json"))
    outlines = extract_polygons(doc, labels=OUTLINE_LABELS)
    assert [p["label"] for p in outlines] == ["turtle", "human", "dugong"]
    assert all(p["flags"]["locked"] is True and p["flags"]["quality"] == "good" for p in outlines)
    boat_shapes = [s for s in doc["shapes"] if s.get("label") == "boat"]
    assert len(boat_shapes) == 1
    assert boat_shapes[0]["flags"].get("locked") is not True
    assert browser.refreshed == [thumb.name]


def test_shift_k_click_unlocks_every_outline_when_mode_off(tmp_path: Path) -> None:
    thumb = _thumb(tmp_path)
    _write_shapes(
        thumb,
        [
            _poly("shark", locked=True, quality="good", draft=False),
            _poly("ray", locked=True, quality="good", draft=False),
        ],
    )
    browser, filt, pos = _grid(tmp_path, thumb)
    filt.eventFilter(browser.view, QKeyEvent(QEvent.KeyPress, Qt.Key_K, Qt.ShiftModifier))
    click = _mouse(
        QEvent.MouseButtonPress, pos, Qt.LeftButton, Qt.LeftButton, Qt.ShiftModifier
    )
    assert filt.eventFilter(browser.view.viewport(), click) is True
    outlines = extract_polygons(
        load_labelme_json(thumb.with_suffix(".json")), labels=OUTLINE_LABELS
    )
    assert [p["label"] for p in outlines] == ["shark", "ray"]
    assert all(p["flags"]["locked"] is False and p["flags"]["quality"] is None for p in outlines)
    assert browser.refreshed == [thumb.name]


def test_click_without_k_does_not_lock_when_mode_off(tmp_path: Path) -> None:
    thumb = _thumb(tmp_path)
    _write_shapes(thumb, [_poly("fish_school")])
    browser, filt, pos = _grid(tmp_path, thumb)
    click = _mouse(QEvent.MouseButtonPress, pos, Qt.LeftButton, Qt.LeftButton)
    assert filt.eventFilter(browser.view.viewport(), click) is False
    outlines = extract_polygons(
        load_labelme_json(thumb.with_suffix(".json")), labels=OUTLINE_LABELS
    )
    assert is_polygon_locked(outlines[0]) is False
    assert browser.refreshed == []


def test_viewer_k_locks_only_the_selected_polygon(tmp_path: Path) -> None:
    _ensure_qapp()
    thumb = _thumb(tmp_path)
    _write_shapes(
        thumb,
        [
            _poly("turtle"),
            _poly("human", points=[[90.0, 90.0], [160.0, 90.0], [160.0, 160.0], [90.0, 160.0]]),
        ],
    )
    dlg = OutlineViewerDialog(None, entries=[(thumb, thumb.name)], start_index=0, display_size=224)
    dlg._selected = 0
    dlg.toggle_lock_selected()
    loaded = extract_polygons(load_labelme_json(thumb.with_suffix(".json")), labels=OUTLINE_LABELS)
    assert loaded[0]["flags"]["locked"] is True
    assert loaded[0]["flags"]["quality"] == "good"
    assert is_polygon_locked(loaded[1]) is False
    dlg.close()


def test_shift_b_replaces_selected_polygon_with_rectangle_and_keeps_label(tmp_path: Path) -> None:
    _ensure_qapp()
    thumb = _thumb(tmp_path)
    _write_shapes(thumb, [_poly("human"), _poly("turtle", points=[[1.0, 1.0], [12.0, 1.0], [12.0, 12.0], [1.0, 12.0]])])
    dlg = OutlineViewerDialog(None, entries=[(thumb, thumb.name)], start_index=0, display_size=320)
    dlg.resize(900, 700)
    dlg.show()
    QApplication.processEvents()
    shortcuts = {sc.key().toString(): sc for sc in dlg.findChildren(QShortcut)}
    assert "Shift+B" in shortcuts
    shortcuts["B"].activated.emit()
    assert dlg.canvas.mode == "box"
    shortcuts["Shift+B"].activated.emit()
    assert dlg.canvas.mode == "replace_rect"
    dlg._selected = 0
    dlg.canvas.set_selected(0)
    origin = _widget(dlg.canvas, 30.0, 25.0)
    end = _widget(dlg.canvas, 100.0, 80.0)
    dlg.canvas.mousePressEvent(_mouse(QEvent.MouseButtonPress, origin, Qt.LeftButton, Qt.LeftButton))
    dlg.canvas.mouseMoveEvent(_mouse(QEvent.MouseMove, end, Qt.NoButton, Qt.LeftButton))
    dlg.canvas.mouseReleaseEvent(_mouse(QEvent.MouseButtonRelease, end, Qt.LeftButton, Qt.NoButton))
    poly = dlg._polygons[0]
    assert poly["label"] == "human"
    assert poly["points"] == [[30.0, 25.0], [100.0, 25.0], [100.0, 80.0], [30.0, 80.0]]
    assert dlg._polygons[1]["label"] == "turtle"
    assert dlg._polygons[1]["points"][0] == [1.0, 1.0]
    assert dlg.canvas.mode == "box"
    with patch(
        "symsorter.ui.outline_dialog.QMessageBox.question",
        return_value=QMessageBox.Discard,
    ):
        dlg.close()


def test_locked_polygon_rectangle_replace_does_not_change_points(tmp_path: Path) -> None:
    canvas = _canvas(
        tmp_path,
        [_poly("ray", locked=True, quality="good", draft=False)],
    )
    before = [list(p) for p in canvas._polygons[0]["points"]]
    canvas.set_mode("replace_rect")
    origin = _widget(canvas, 20.0, 20.0)
    end = _widget(canvas, 90.0, 70.0)
    canvas.mousePressEvent(_mouse(QEvent.MouseButtonPress, origin, Qt.LeftButton, Qt.LeftButton))
    canvas.mouseReleaseEvent(_mouse(QEvent.MouseButtonRelease, end, Qt.LeftButton, Qt.NoButton))
    assert canvas._polygons[0]["points"] == before
    assert canvas._polygons[0]["label"] == "ray"
