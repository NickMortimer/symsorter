"""Tests for outline LabelMe load + pixmap overlay helpers."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from PySide6.QtWidgets import QApplication

from symsorter.outline.export_labelme import (
    extract_polygons,
    labelme_path_for_thumb,
    load_labelme_json,
)
from symsorter.ui.outline_dialog import render_thumb_with_polygons


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_labelme_path_and_extract(tmp_path: Path) -> None:
    thumb = tmp_path / "051_DJIP4_RGB_AU_GRAV_20221023T064910_0723_det_10_turtle_3_224px.jpg"
    Image.new("RGB", (224, 224), color=(10, 20, 30)).save(thumb)
    ann = {
        "shapes": [
            {
                "label": "turtle",
                "shape_type": "polygon",
                "points": [[8, 8], [216, 8], [216, 216], [8, 216]],
                "flags": {"draft": True, "backend": "sam"},
            }
        ],
        "imagePath": thumb.name,
        "imageHeight": 224,
        "imageWidth": 224,
    }
    json_path = labelme_path_for_thumb(thumb)
    json_path.write_text(json.dumps(ann), encoding="utf-8")

    loaded = load_labelme_json(json_path)
    polys = extract_polygons(loaded)
    assert len(polys) == 1
    assert polys[0]["label"] == "turtle"
    assert len(polys[0]["points"]) == 4
    assert polys[0]["flags"]["backend"] == "sam"


def test_extract_ignores_non_polygon() -> None:
    data = {
        "shapes": [
            {"label": "box", "shape_type": "rectangle", "points": [[0, 0], [10, 10]]},
            {
                "label": "turtle",
                "shape_type": "polygon",
                "points": [[1, 1], [2, 1], [2, 2]],
            },
        ]
    }
    polys = extract_polygons(data)
    assert len(polys) == 1
    assert polys[0]["label"] == "turtle"


def test_render_thumb_with_polygons(tmp_path: Path) -> None:
    _ensure_qapp()
    thumb = tmp_path / "thumb.jpg"
    Image.new("RGB", (224, 224), color=(80, 90, 100)).save(thumb)
    polys = [
        {
            "label": "turtle",
            "points": [[20.0, 20.0], [200.0, 20.0], [200.0, 200.0], [20.0, 200.0]],
            "flags": {},
        }
    ]
    pix = render_thumb_with_polygons(thumb, polys, display_size=224)
    assert not pix.isNull()
    assert pix.width() == 224
    assert pix.height() == 224


def test_lock_auto_saves_labelme(tmp_path: Path) -> None:
    """Locking a polygon (K / Lock button) persists flags immediately."""
    _ensure_qapp()
    from symsorter.outline.export_labelme import is_polygon_locked, load_labelme_json
    from symsorter.ui.outline_dialog import OutlineViewerDialog

    thumb = tmp_path / "051_DJIP4_RGB_AU_GRAV_20221023T064910_0723_det_10_turtle_3_224px.jpg"
    Image.new("RGB", (224, 224), color=(10, 20, 30)).save(thumb)
    ann = {
        "shapes": [
            {
                "label": "turtle",
                "shape_type": "polygon",
                "points": [[8, 8], [216, 8], [216, 216], [8, 216]],
                "flags": {"draft": True},
            }
        ],
        "imagePath": thumb.name,
        "imageHeight": 224,
        "imageWidth": 224,
    }
    thumb.with_suffix(".json").write_text(json.dumps(ann), encoding="utf-8")

    dlg = OutlineViewerDialog(
        None, entries=[(thumb, thumb.name)], start_index=0, display_size=224
    )
    assert len(dlg._polygons) == 1
    assert is_polygon_locked(dlg._polygons[0]) is False
    dlg.toggle_lock_selected()
    assert dlg._dirty is False
    loaded = load_labelme_json(thumb.with_suffix(".json"))
    shapes = [s for s in loaded["shapes"] if s.get("shape_type") == "polygon"]
    assert len(shapes) == 1
    assert shapes[0]["flags"]["locked"] is True
    assert shapes[0]["flags"]["quality"] == "good"
    dlg.close()


def test_canvas_double_click_removes_vertex(tmp_path: Path) -> None:
    _ensure_qapp()
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtCore import QEvent

    from symsorter.ui.outline_dialog import OutlineCanvas

    thumb = tmp_path / "t.jpg"
    Image.new("RGB", (224, 224), color=(1, 2, 3)).save(thumb)
    canvas = OutlineCanvas()
    canvas.resize(224, 224)
    canvas.set_mode("edit")
    from PySide6.QtGui import QPixmap

    pix = QPixmap(str(thumb))
    polys = [
        {
            "label": "turtle",
            "points": [[20.0, 20.0], [200.0, 20.0], [200.0, 200.0], [20.0, 200.0], [110.0, 110.0]],
            "flags": {},
        }
    ]
    canvas.set_scene(
        pix,
        polys,
        selected_index=0,
        image_width=224,
        image_height=224,
        refit=True,
    )
    assert len(canvas._polygons[0]["points"]) == 5

    # Map image (20,20) → widget coords using canvas transform
    wx = int(20.0 * canvas._zoom + canvas._ox)
    wy = int(20.0 * canvas._zoom + canvas._oy)
    from PySide6.QtCore import QPointF

    event = QMouseEvent(
        QEvent.Type.MouseButtonDblClick,
        QPointF(wx, wy),
        Qt.LeftButton,
        Qt.LeftButton,
        Qt.NoModifier,
    )
    canvas.mouseDoubleClickEvent(event)
    assert len(canvas._polygons[0]["points"]) == 4


def test_edit_click_edge_inserts_and_arms_drag(tmp_path: Path) -> None:
    _ensure_qapp()
    from PySide6.QtGui import QPixmap

    from symsorter.ui.outline_dialog import OutlineCanvas

    thumb = tmp_path / "t.jpg"
    Image.new("RGB", (224, 224), color=(1, 2, 3)).save(thumb)
    canvas = OutlineCanvas()
    canvas.resize(400, 400)
    canvas.show()
    canvas.set_mode("edit")
    polys = [
        {
            "label": "turtle",
            "points": [[40.0, 40.0], [180.0, 40.0], [180.0, 180.0], [100.0, 200.0], [40.0, 180.0]],
            "flags": {},
        }
    ]
    canvas.set_scene(
        QPixmap(str(thumb)),
        polys,
        selected_index=0,
        image_width=224,
        image_height=224,
        refit=True,
    )
    assert len(canvas._polygons[0]["points"]) == 5
    # Midpoint of top edge of a polygon, not a box
    canvas._edit_press(110.0, 40.0)
    assert len(canvas._polygons[0]["points"]) == 6
    assert canvas._drag_vertex == 1
    assert abs(canvas._polygons[0]["points"][1][0] - 110.0) < 2.0


def test_click_lasso_finish_on_start_and_enter(tmp_path: Path) -> None:
    _ensure_qapp()
    from PySide6.QtGui import QPixmap

    from symsorter.ui.outline_dialog import OutlineCanvas

    thumb = tmp_path / "t.jpg"
    Image.new("RGB", (224, 224), color=(5, 6, 7)).save(thumb)
    canvas = OutlineCanvas()
    canvas.resize(400, 400)
    canvas.set_mode("lasso")
    # Square with an extra vertex inside that the lasso will remove
    polys = [
        {
            "label": "turtle",
            "points": [
                [10.0, 10.0],
                [200.0, 10.0],
                [200.0, 200.0],
                [100.0, 100.0],  # inside lasso
                [10.0, 200.0],
            ],
            "flags": {},
        }
    ]
    canvas.set_scene(
        QPixmap(str(thumb)),
        polys,
        selected_index=0,
        image_width=224,
        image_height=224,
        refit=True,
    )

    # Simulate three click placements (press+release without drag)
    from PySide6.QtCore import QPoint

    def click_img(ix: float, iy: float) -> None:
        wx = int(ix * canvas._zoom + canvas._ox)
        wy = int(iy * canvas._zoom + canvas._oy)
        canvas._lasso_press_widget = QPoint(wx, wy)
        canvas._lasso_press_img = (ix, iy)
        canvas._drawing_lasso = False
        # Fake a left-button release path
        class _E:
            def button(self):
                from PySide6.QtCore import Qt

                return Qt.LeftButton

        canvas.mouseReleaseEvent(_E())

    click_img(60.0, 60.0)
    click_img(140.0, 60.0)
    click_img(140.0, 140.0)
    assert len(canvas._lasso) == 3

    # Close by clicking near start
    click_img(61.0, 61.0)
    assert canvas._lasso == []
    pts = canvas._polygons[0]["points"]
    assert [100.0, 100.0] not in pts
    assert len(pts) == 4

    # Rebuild and finish with Enter API
    canvas.set_mode("lasso")
    canvas._polygons[0]["points"] = [
        [10.0, 10.0],
        [200.0, 10.0],
        [200.0, 200.0],
        [100.0, 100.0],
        [10.0, 200.0],
    ]
    canvas._lasso = [(60.0, 60.0), (140.0, 60.0), (140.0, 140.0), (60.0, 140.0)]
    assert canvas._finish_click_lasso() is True
    assert canvas._lasso == []
    assert [100.0, 100.0] not in canvas._polygons[0]["points"]


# --- sealed / dropped survey marks ------------------------------------------

_ROI_HEADER = (
    "view,crop_basename,flight,x1,y1,x2,y2,confidence,class_name,original_image,status"
)
_SQUARE = [[8, 8], [216, 8], [216, 216], [8, 216]]


def _survey_thumb(folder: Path, name: str, *, poly: bool, locked: bool = False) -> Path:
    thumb = folder / name
    Image.new("RGB", (224, 224), color=(10, 20, 30)).save(thumb)
    if poly:
        flags = {"draft": True}
        if locked:
            flags.update(locked=True, quality="good")
        ann = {
            "shapes": [
                {
                    "label": "turtle",
                    "shape_type": "polygon",
                    "points": _SQUARE,
                    "flags": flags,
                }
            ],
            "imagePath": name,
            "imageHeight": 224,
            "imageWidth": 224,
        }
        thumb.with_suffix(".json").write_text(json.dumps(ann), encoding="utf-8")
    return thumb


def _survey_setup(tmp_path: Path, rows: dict[str, str], **list_text: str):
    """Write ROI CSV (thumb name -> flight) and optional lists; return FrameSettings."""
    from symsorter.ui.frame_settings import FrameSettings

    csv = tmp_path / "roi.csv"
    lines = [_ROI_HEADER] + [
        f"surface,{name},{flight},1,1,2,2,0.5,t,/x/{flight}/DJI_0001.JPG,ok"
        for name, flight in rows.items()
    ]
    csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    paths = {}
    for key, text in list_text.items():
        p = tmp_path / f"{key}.txt"
        p.write_text(text, encoding="utf-8")
        paths[key] = p
    return FrameSettings(
        [], csv, sealed_list=paths.get("sealed"), dropped_list=paths.get("dropped")
    )


def _survey_dialog(entries, settings):
    from symsorter.ui.outline_dialog import OutlineViewerDialog

    _ensure_qapp()
    return OutlineViewerDialog(
        None,
        entries=[(p, p.name) for p in entries],
        start_index=0,
        display_size=224,
        frame_settings=settings,
    )


def test_viewer_sealed_banner_and_no_save(tmp_path: Path) -> None:
    t = _survey_thumb(tmp_path, "sealed_224px.jpg", poly=True)
    settings = _survey_setup(
        tmp_path, {t.name: "SEAL_1"}, sealed="AU/X/SEAL_1\n"
    )
    before = t.with_suffix(".json").read_text(encoding="utf-8")
    dlg = _survey_dialog([t], settings)
    assert dlg.survey_status(t) == "sealed"
    assert dlg._survey_blocked is True
    assert not dlg.survey_banner.isHidden()
    assert dlg.survey_banner.text() == "Sealed survey: not for annotation"
    assert not dlg.canvas.isEnabled()
    assert not dlg.save_btn.isEnabled() and not dlg.lock_btn.isEnabled()
    assert not dlg.save_next_btn.isEnabled() and not dlg.sam_boxes_btn.isEnabled()
    assert dlg.save_current() is False
    assert t.with_suffix(".json").read_text(encoding="utf-8") == before
    dlg.close()


def test_viewer_dropped_banner(tmp_path: Path) -> None:
    t = _survey_thumb(tmp_path, "dropped_224px.jpg", poly=False)
    settings = _survey_setup(tmp_path, {t.name: "DROP_1"}, dropped="DROP_1\n")
    dlg = _survey_dialog([t], settings)
    assert dlg.survey_banner.text() == "Dropped survey: not used for training"
    assert not dlg.survey_banner.isHidden()
    assert dlg._survey_blocked is True
    assert dlg.save_current() is False
    assert not t.with_suffix(".json").exists()
    dlg.close()


def test_viewer_unknown_note_allows_edit(tmp_path: Path) -> None:
    t = _survey_thumb(tmp_path, "unk_224px.jpg", poly=True)
    settings = _survey_setup(tmp_path, {"other.jpg": "O_1"}, sealed="S_1\n")
    dlg = _survey_dialog([t], settings)
    assert dlg.survey_banner.text() == "Survey unknown: no ROI row"
    assert not dlg.survey_banner.isHidden()
    assert dlg._survey_blocked is False
    assert dlg.canvas.isEnabled() and dlg.save_btn.isEnabled()
    assert dlg.save_current() is True
    dlg.close()


def test_viewer_open_hides_banner(tmp_path: Path) -> None:
    t = _survey_thumb(tmp_path, "open_224px.jpg", poly=True)
    settings = _survey_setup(tmp_path, {t.name: "O_1"}, sealed="S_1\n")
    dlg = _survey_dialog([t], settings)
    assert dlg.survey_banner.isHidden()
    assert dlg._survey_blocked is False
    dlg.close()


def test_viewer_no_lists_never_shows_banner(tmp_path: Path) -> None:
    t = _survey_thumb(tmp_path, "nolist_224px.jpg", poly=True)
    settings = _survey_setup(tmp_path, {"other.jpg": "O_1"})
    dlg = _survey_dialog([t], settings)
    assert dlg.survey_banner.isHidden()
    assert dlg._survey_blocked is False
    dlg.close()


def test_viewer_save_next_skips_sealed(tmp_path: Path) -> None:
    a = _survey_thumb(tmp_path, "a_224px.jpg", poly=True, locked=True)
    s = _survey_thumb(tmp_path, "b_224px.jpg", poly=False)
    c = _survey_thumb(tmp_path, "c_224px.jpg", poly=False)
    settings = _survey_setup(
        tmp_path,
        {a.name: "O_1", s.name: "SEAL_1", c.name: "O_2"},
        sealed="SEAL_1\n",
    )
    dlg = _survey_dialog([a, s, c], settings)
    dlg.save_and_next()
    assert dlg.index == 2
    assert not s.with_suffix(".json").exists()
    dlg.close()


def test_viewer_save_next_on_blocked_advances_without_saving(tmp_path: Path) -> None:
    s = _survey_thumb(tmp_path, "s_224px.jpg", poly=False)
    c = _survey_thumb(tmp_path, "c_224px.jpg", poly=False)
    settings = _survey_setup(
        tmp_path, {s.name: "SEAL_1", c.name: "O_2"}, sealed="SEAL_1\n"
    )
    dlg = _survey_dialog([s, c], settings)
    dlg.save_and_next()
    assert dlg.index == 1
    assert not s.with_suffix(".json").exists()
    assert dlg._survey_blocked is False and dlg.canvas.isEnabled()
    dlg.close()


def test_viewer_missing_sealed_list_is_no_list(tmp_path: Path) -> None:
    from symsorter.ui.frame_settings import FrameSettings

    t = _survey_thumb(tmp_path, "m_224px.jpg", poly=True)
    base = _survey_setup(tmp_path, {t.name: "SEAL_1"})
    settings = FrameSettings([], base.roi_csv, sealed_list=tmp_path / "missing.txt")
    dlg = _survey_dialog([t], settings)
    assert dlg.survey_banner.isHidden()
    assert dlg._survey_blocked is False
    assert "sealed list not found" in dlg.status_label.text()
    dlg.close()


def test_frame_settings_roundtrip_lists(tmp_path: Path, monkeypatch) -> None:
    from PySide6.QtCore import QSettings

    from symsorter.ui.frame_settings import (
        FrameSettings,
        load_frame_settings,
        save_frame_settings,
    )

    _ensure_qapp()
    ini = tmp_path / "settings.ini"
    monkeypatch.setattr(
        "symsorter.ui.frame_settings.QSettings",
        lambda *_a, **_k: QSettings(str(ini), QSettings.Format.IniFormat),
    )
    save_frame_settings(
        FrameSettings([], None, sealed_list=tmp_path / "s.txt", dropped_list=tmp_path / "d.txt")
    )
    loaded = load_frame_settings()
    assert loaded.sealed_list == tmp_path / "s.txt"
    assert loaded.dropped_list == tmp_path / "d.txt"
    save_frame_settings(FrameSettings())
    loaded = load_frame_settings()
    assert loaded.sealed_list is None and loaded.dropped_list is None


def test_viewer_unknown_banner_style_muted(tmp_path: Path) -> None:
    sealed = _survey_thumb(tmp_path, "s_224px.jpg", poly=False)
    other = _survey_thumb(tmp_path, "u_224px.jpg", poly=False)
    settings = _survey_setup(tmp_path, {sealed.name: "SEAL_1"}, sealed="SEAL_1\n")
    dlg = _survey_dialog([sealed, other], settings)
    strong = dlg.survey_banner.styleSheet()
    dlg.index = 1
    dlg.refresh()
    assert dlg.survey_banner.text() == "Survey unknown: no ROI row"
    assert dlg.survey_banner.styleSheet() != strong
    dlg.close()


def test_viewer_survey_status_missing_csv_column(tmp_path: Path) -> None:
    t = _survey_thumb(tmp_path, "k_224px.jpg", poly=False)
    settings = _survey_setup(tmp_path, {t.name: "OPEN_1"}, sealed="S_1\n")
    settings.roi_csv.write_text("view,crop_basename,status\nsurface,k_224px.jpg,ok\n", encoding="utf-8")
    dlg = _survey_dialog([t], settings)
    assert dlg.survey_status(t) == "unknown"
    dlg.close()


def test_viewer_save_marks_moved_polygon_edited(tmp_path: Path) -> None:
    t = _survey_thumb(tmp_path, "e_224px.jpg", poly=False)
    other = [[20, 20], [60, 20], [60, 60]]
    t.with_suffix(".json").write_text(json.dumps({
        "shapes": [
            {"label": "turtle", "shape_type": "polygon", "points": _SQUARE,
             "flags": {"draft": True, "source": "roi_box_sam"}},
            {"label": "turtle", "shape_type": "polygon", "points": other,
             "flags": {"draft": True, "source": "roi_box_sam"}},
        ], "imagePath": t.name, "imageHeight": 224, "imageWidth": 224}), encoding="utf-8")
    dlg = _survey_dialog([t], None)
    dlg._polygons[0]["points"] = [[p[0] + 5, p[1]] for p in _SQUARE]
    assert dlg.save_current() is True
    shapes = json.loads(t.with_suffix(".json").read_text())["shapes"]
    assert shapes[0]["flags"].get("edited") is True
    assert not shapes[1]["flags"].get("edited")
    assert shapes[0]["flags"]["source"] == "roi_box_sam"
    dlg.close()


def test_viewer_save_marks_new_polygon_edited(tmp_path: Path) -> None:
    t = _survey_thumb(tmp_path, "n_224px.jpg", poly=False)
    dlg = _survey_dialog([t], None)
    dlg._polygons.append({"label": "turtle", "points": _SQUARE, "flags": {}})
    assert dlg.save_current() is True
    [shape] = json.loads(t.with_suffix(".json").read_text())["shapes"]
    assert shape["flags"].get("edited") is True
    dlg.close()
