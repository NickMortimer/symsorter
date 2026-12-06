"""Dot review window: class keys, clicks in image pixels, save and resume."""
import json

import pytest
from PIL import Image
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import (
    QColor,
    QFocusEvent,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QWheelEvent,
)
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLabel

import symsorter.ui.slice_review as sr
from symsorter.blind.dots import (
    DOT_CLASSES,
    DotProject,
    DotRow,
    append_row,
    load_rows,
    save_project,
)
from symsorter.outline.edit_geom import fit_view, zoom_at_pointer
from symsorter.ui.dot_review import DotReviewDialog
from symsorter.ui.slice_review import open_slice_project_dialog

# 400×300 view, 752² image kept square: scale 300/752, letterbox x = 50.
_CLICK = QPoint(80, 30)
_CLICK_IMAGE = (75.2, 75.2)


def _status(k, n, cls="turtle_surface"):
    return f"slice {k} / {n} · class: {cls}"


def _project(tmp_path, n=3, done=0):
    slices = tuple(f"leak-frame-{i}" for i in range(n))
    save_project(tmp_path, DotProject("set-1", "rev-1", "ada", slices))
    images = tmp_path / "images"
    images.mkdir()
    for sid in slices:
        Image.new("RGB", (752, 752), (12, 40, 70)).save(
            images / f"{sid}.jpg", quality=92
        )
    for sid in slices[:done]:
        append_row(
            tmp_path / "review.jsonl",
            DotRow(sid, "set-1", "rev-1", "ada", "2026-12-05T00:00:00+08:00", (), 1.0),
        )
    return slices


def _open(qapp, path):
    dlg = DotReviewDialog(path)
    dlg.show()
    dlg.view.setFixedSize(400, 300)
    qapp.processEvents()
    assert (dlg.view.width(), dlg.view.height()) == (400, 300)
    return dlg


def _texts(dlg):
    labels = " ".join(w.text() for w in dlg.findChildren(QLabel))
    return f"{dlg.windowTitle()} {labels}"


def _place(qapp, dlg):
    QTest.keyClick(dlg, Qt.Key_3)
    QTest.mouseClick(dlg.view, Qt.LeftButton, Qt.NoModifier, QPoint(10, 10))
    QTest.mouseClick(dlg.view, Qt.LeftButton, Qt.NoModifier, _CLICK)
    qapp.processEvents()


def test_opens_at_first_not_done(qapp, tmp_path):
    _project(tmp_path, n=3, done=1)
    dlg = _open(qapp, tmp_path)
    assert dlg.status_label.text() == _status(2, 3)


@pytest.mark.parametrize(
    "key,name",
    [
        (Qt.Key_1, "turtle_surface"),
        (Qt.Key_2, "turtle_deep"),
        (Qt.Key_3, "dugong"),
        (Qt.Key_4, "ray"),
        (Qt.Key_5, "shark"),
        (Qt.Key_6, "other_animal"),
        (Qt.Key_U, "unsure"),
    ],
)
def test_class_keys_set_status(qapp, tmp_path, key, name):
    _project(tmp_path, n=1)
    dlg = _open(qapp, tmp_path)
    QTest.keyClick(dlg, key)
    assert dlg.status_label.text() == _status(1, 1, name)


def test_unknown_key_leaves_class(qapp, tmp_path):
    _project(tmp_path, n=1)
    dlg = _open(qapp, tmp_path)
    QTest.keyClick(dlg, Qt.Key_Q)
    assert dlg.status_label.text() == _status(1, 1)


def test_click_places_dugong_at_image_pixel(qapp, tmp_path):
    _project(tmp_path, n=1)
    dlg = _open(qapp, tmp_path)
    centre = dlg.to_image(QPointF(200, 150))
    assert (centre.x(), centre.y()) == pytest.approx((376, 376), abs=0.05)
    mapped = dlg.to_image(QPointF(_CLICK))
    assert (mapped.x(), mapped.y()) == pytest.approx(_CLICK_IMAGE, abs=0.05)
    _place(qapp, dlg)
    assert len(dlg.dots) == 1
    dot = dlg.dots[0]
    assert dot.cls == "dugong"
    assert (dot.x, dot.y) == pytest.approx((mapped.x(), mapped.y()), abs=0.01)


def test_click_on_dot_removes_it(qapp, tmp_path):
    _project(tmp_path, n=1)
    dlg = _open(qapp, tmp_path)
    _place(qapp, dlg)
    QTest.mouseClick(dlg.view, Qt.LeftButton, Qt.NoModifier, _CLICK)
    assert dlg.dots == ()


def test_undo_restores_removed_dot(qapp, tmp_path):
    _project(tmp_path, n=1)
    dlg = _open(qapp, tmp_path)
    _place(qapp, dlg)
    placed = dlg.dots[0]
    QTest.mouseClick(dlg.view, Qt.LeftButton, Qt.NoModifier, _CLICK)
    QTest.keyClick(dlg, Qt.Key_Z)
    assert len(dlg.dots) == 1
    assert dlg.dots[0].cls == "dugong"
    assert (dlg.dots[0].x, dlg.dots[0].y) == pytest.approx(
        (placed.x, placed.y), abs=0.01
    )


def test_done_appends_row_and_advances(qapp, tmp_path):
    slices = _project(tmp_path, n=3)
    dlg = _open(qapp, tmp_path)
    _place(qapp, dlg)
    mapped = dlg.to_image(QPointF(_CLICK))
    QTest.keyClick(dlg, Qt.Key_D)
    rows = load_rows(tmp_path / "review.jsonl")
    assert list(rows) == [slices[0]]
    row = rows[slices[0]]
    assert row.set_uuid == "set-1"
    assert row.review_uuid == "rev-1" and row.reviewer_id == "ada"
    assert 0 <= row.seconds < 30
    assert len(row.dots) == 1 and row.dots[0].cls == "dugong"
    assert (row.dots[0].x, row.dots[0].y) == pytest.approx(
        (mapped.x(), mapped.y()), abs=0.01
    )
    assert dlg.status_label.text() == _status(2, 3, "dugong")  # class carries over


def test_done_autorepeat_does_not_skip(qapp, tmp_path):
    _project(tmp_path, n=3)
    dlg = _open(qapp, tmp_path)
    QTest.keyClick(dlg, Qt.Key_D)
    repeat = QKeyEvent(QEvent.Type.KeyPress, Qt.Key_D, Qt.NoModifier, "d", True, 1)
    dlg.keyPressEvent(repeat)
    assert dlg.status_label.text() == _status(2, 3)


def test_reopen_resumes_at_first_not_done(qapp, tmp_path):
    _project(tmp_path, n=3, done=1)
    dlg = _open(qapp, tmp_path)
    QTest.keyClick(dlg, Qt.Key_D)
    dlg.close()
    again = _open(qapp, tmp_path)
    assert again.status_label.text() == _status(3, 3)
    rows = load_rows(tmp_path / "review.jsonl")
    assert rows["leak-frame-1"].dots == ()


def test_last_slice_shows_all_done(qapp, tmp_path):
    slices = _project(tmp_path, n=1)
    dlg = _open(qapp, tmp_path)
    QTest.keyClick(dlg, Qt.Key_D)
    assert dlg.status_label.text() == "All slices done"
    assert load_rows(tmp_path / "review.jsonl")[slices[0]].dots == ()
    dlg.close()
    assert _open(qapp, tmp_path).status_label.text() == "All slices done"


def test_title_and_labels_contain_no_file_name(qapp, tmp_path):
    slices = _project(tmp_path, n=3, done=1)
    dlg = _open(qapp, tmp_path)
    text = _texts(dlg)
    for sid in slices:
        assert f"{sid}.jpg" not in text
        assert sid not in text
    assert "images" not in text
    assert "score" not in text.lower() and "stratum" not in text.lower()
    assert str(tmp_path) not in text


def test_open_slice_project_dialog_routes_dot_schema(qapp, tmp_path, monkeypatch):
    _project(tmp_path, n=2, done=1)
    monkeypatch.setattr(
        sr, "_ask_settings", lambda *a, **k: pytest.fail("must not ask")
    )
    sr._OPEN.clear()
    dlg = open_slice_project_dialog(None, tmp_path)
    try:
        assert isinstance(dlg, DotReviewDialog)
        assert dlg.isVisible()
        assert dlg.status_label.text() == _status(2, 2)
        assert open_slice_project_dialog(None, tmp_path) is dlg
        assert "leak-frame-" not in _texts(dlg)
    finally:
        dlg.close()
        sr._OPEN.clear()


def _wheel(widget, pos: QPointF, delta: int) -> None:
    local = QPointF(pos)
    event = QWheelEvent(
        local,
        QPointF(widget.mapToGlobal(local.toPoint())),
        QPoint(0, 0),
        QPoint(0, delta),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    widget.wheelEvent(event)


def _mouse(widget, kind, pos: QPoint, button, buttons, mods=Qt.NoModifier) -> None:
    local = QPointF(pos)
    event = QMouseEvent(
        kind,
        local,
        QPointF(widget.mapToGlobal(pos)),
        button,
        buttons,
        mods,
    )
    if kind == QEvent.Type.MouseButtonPress:
        widget.mousePressEvent(event)
    elif kind == QEvent.Type.MouseMove:
        widget.mouseMoveEvent(event)
    else:
        widget.mouseReleaseEvent(event)


def _render(widget) -> QImage:
    image = QImage(widget.size(), QImage.Format_ARGB32)
    image.fill(QColor(20, 20, 20))
    painter = QPainter(image)
    try:
        widget.render(painter, QPoint())
    finally:
        painter.end()
    return image


def test_wheel_up_maps_click_to_zoomed_pixel(qapp, tmp_path):
    _project(tmp_path, n=1)
    dlg = _open(qapp, tmp_path)
    pointer = QPointF(80, 30)
    other = QPointF(200, 150)
    focus_before = dlg.to_image(pointer)
    z, ox, oy = fit_view(view_w=400, view_h=300, img_w=752, img_h=752)
    nz, nox, noy = zoom_at_pointer(
        zoom=z, offset_x=ox, offset_y=oy,
        pointer_x=float(pointer.x()), pointer_y=float(pointer.y()), factor=1.15,
    )
    _wheel(dlg.view, pointer, 120)
    focus = dlg.to_image(pointer)
    mapped = dlg.to_image(other)
    assert (focus.x(), focus.y()) == pytest.approx(
        (focus_before.x(), focus_before.y()), abs=0.05
    )
    assert (mapped.x(), mapped.y()) == pytest.approx(
        ((other.x() - nox) / nz, (other.y() - noy) / nz), abs=0.05
    )
    QTest.mouseClick(dlg.view, Qt.LeftButton, Qt.NoModifier, QPoint(200, 150))
    assert len(dlg.dots) == 1
    assert (dlg.dots[0].x, dlg.dots[0].y) == pytest.approx(
        (mapped.x(), mapped.y()), abs=0.05
    )


def test_right_drag_pans_and_adds_no_dot(qapp, tmp_path):
    _project(tmp_path, n=1)
    dlg = _open(qapp, tmp_path)
    before = dlg.to_image(QPointF(200, 150))
    view = dlg.view
    _mouse(view, QEvent.Type.MouseButtonPress, QPoint(100, 100),
           Qt.RightButton, Qt.RightButton)
    assert view.cursor().shape() == Qt.ClosedHandCursor
    _mouse(view, QEvent.Type.MouseMove, QPoint(150, 130),
           Qt.NoButton, Qt.RightButton)
    _mouse(view, QEvent.Type.MouseButtonRelease, QPoint(150, 130),
           Qt.RightButton, Qt.NoButton)
    assert view.cursor().shape() == Qt.ArrowCursor
    after = dlg.to_image(QPointF(200, 150))
    zoom = 300 / 752
    assert after.x() == pytest.approx(before.x() - 50 / zoom, abs=0.05)
    assert after.y() == pytest.approx(before.y() - 30 / zoom, abs=0.05)
    assert dlg.dots == ()


def test_alt_left_drag_pans_and_adds_no_dot(qapp, tmp_path):
    _project(tmp_path, n=1)
    dlg = _open(qapp, tmp_path)
    before = dlg.to_image(QPointF(200, 150))
    view = dlg.view
    mods = Qt.AltModifier
    _mouse(view, QEvent.Type.MouseButtonPress, QPoint(80, 40),
           Qt.LeftButton, Qt.LeftButton, mods)
    assert view.cursor().shape() == Qt.ClosedHandCursor
    _mouse(view, QEvent.Type.MouseMove, QPoint(110, 70),
           Qt.NoButton, Qt.LeftButton, mods)
    _mouse(view, QEvent.Type.MouseButtonRelease, QPoint(110, 70),
           Qt.LeftButton, Qt.NoButton, mods)
    after = dlg.to_image(QPointF(200, 150))
    zoom = 300 / 752
    assert after.x() == pytest.approx(before.x() - 30 / zoom, abs=0.05)
    assert after.y() == pytest.approx(before.y() - 30 / zoom, abs=0.05)
    assert dlg.dots == ()


def test_f_refits(qapp, tmp_path):
    _project(tmp_path, n=1)
    dlg = _open(qapp, tmp_path)
    _wheel(dlg.view, QPointF(80, 30), 120)
    zoomed = dlg.to_image(QPointF(200, 150))
    assert (zoomed.x(), zoomed.y()) != pytest.approx((376, 376), abs=1)
    QTest.keyClick(dlg, Qt.Key_F)
    fitted = dlg.to_image(QPointF(200, 150))
    assert (fitted.x(), fitted.y()) == pytest.approx((376, 376), abs=0.05)


def test_new_slice_opens_fitted(qapp, tmp_path):
    _project(tmp_path, n=2)
    dlg = _open(qapp, tmp_path)
    _wheel(dlg.view, QPointF(80, 30), 120)
    zoomed = dlg.to_image(QPointF(200, 150))
    assert (zoomed.x(), zoomed.y()) != pytest.approx((376, 376), abs=1)
    QTest.keyClick(dlg, Qt.Key_D)
    assert dlg.status_label.text() == _status(2, 2)
    fitted = dlg.to_image(QPointF(200, 150))
    assert (fitted.x(), fitted.y()) == pytest.approx((376, 376), abs=0.05)


def test_marker_is_filled_disc_with_black_ring(qapp, tmp_path):
    _project(tmp_path, n=1)
    dlg = _open(qapp, tmp_path)
    QTest.keyClick(dlg, Qt.Key_3)
    QTest.mouseClick(dlg.view, Qt.LeftButton, Qt.NoModifier, QPoint(200, 150))
    qapp.processEvents()
    dlg.view.repaint()

    def _assert_ring(image: QImage) -> None:
        fill = image.pixelColor(200, 150)
        assert fill.blue() > 140 and fill.blue() > fill.red()
        inner = image.pixelColor(203, 150)
        assert inner.blue() > 100
        ring = image.pixelColor(207, 150)
        assert ring.red() < 40 and ring.green() < 40 and ring.blue() < 40

    _assert_ring(_render(dlg.view))
    _wheel(dlg.view, QPointF(200, 150), 120)
    dlg.view.repaint()
    _assert_ring(_render(dlg.view))


def _popup(qapp, dlg):
    QTest.mouseClick(dlg.ref_cell, Qt.LeftButton)
    qapp.processEvents()
    pop = dlg._popup
    assert pop is not None and pop.isVisible()
    return pop


def _near(colour, expected, tol=8) -> bool:
    return (
        abs(colour.red() - expected.red()) <= tol
        and abs(colour.green() - expected.green()) <= tol
        and abs(colour.blue() - expected.blue()) <= tol
    )


def _count_near(image, expected) -> int:
    n = 0
    for y in range(image.height()):
        for x in range(image.width()):
            if _near(image.pixelColor(x, y), expected):
                n += 1
    return n


def test_cell_shows_current_class_name_and_letter(qapp, tmp_path):
    _project(tmp_path, n=1)
    dlg = _open(qapp, tmp_path)
    assert dlg.ref_cell.x() < dlg.view.x()
    assert dlg.ref_cell.y() <= dlg.view.y()
    assert "#ffb000" in dlg.ref_cell.styleSheet()
    assert dlg.ref_cell.lines == ("turtle_surface", "1")
    assert dlg.ref_cell.previous == "turtle_deep"
    assert not dlg.ref_cell.pixmap().isNull()
    image = dlg.ref_cell.pixmap().toImage()
    side = image.width()
    assert _near(image.pixelColor(side // 2, side // 2), QColor("#2ca02c"))
    QTest.keyClick(dlg, Qt.Key_3)
    assert dlg.ref_cell.lines == ("dugong", "3")
    assert dlg.status_label.text() == _status(1, 1, "dugong")


def test_click_cell_opens_popup_tiles_in_key_order(qapp, tmp_path):
    _project(tmp_path, n=1)
    dlg = _open(qapp, tmp_path)
    pop = _popup(qapp, dlg)
    assert pop.windowFlags() & Qt.Popup
    assert pop.testAttribute(Qt.WA_DeleteOnClose)
    assert "#202020" in pop.styleSheet()
    tiles = pop.tiles
    assert len(tiles) == 7
    assert [tile.key for tile in tiles] == ["1", "2", "3", "4", "5", "6", "U"]
    assert [tile.class_name for tile in tiles] == list(DOT_CLASSES)
    assert [tile.name_label.text() for tile in tiles] == list(DOT_CLASSES)
    assert [tile.letter_label.text() for tile in tiles] == ["1", "2", "3", "4", "5", "6", "U"]
    assert all(tile.plain for tile in tiles)
    colour = tiles[2].swatch.pixmap().toImage().pixelColor(8, 8)
    assert colour.name() == QColor("#1f77b4").name()
    assert tiles[2].swatch.pixmap().width() == 96
    assert tiles[2].swatch.pixmap().height() == 96


def test_popup_ray_tile_selects_ray_and_closes(qapp, tmp_path):
    _project(tmp_path, n=1)
    legend = tmp_path / "legend"
    legend.mkdir()
    Image.new("RGB", (40, 20), (240, 10, 10)).save(legend / "ray.jpg", quality=92)
    path = tmp_path / "project.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["legend"] = {name: None for name in DOT_CLASSES}
    raw["legend"]["ray"] = "legend/ray.jpg"
    path.write_text(json.dumps(raw), encoding="utf-8")
    dlg = _open(qapp, tmp_path)
    pop = _popup(qapp, dlg)
    by_name = {tile.class_name: tile for tile in pop.tiles}
    assert by_name["dugong"].plain
    plain = by_name["dugong"].swatch.pixmap().toImage().pixelColor(8, 8)
    assert plain.name() == QColor("#1f77b4").name()
    ray = by_name["ray"]
    assert not ray.plain
    assert ray.swatch.pixmap().width() == 96
    assert ray.swatch.pixmap().height() == 96
    red = ray.swatch.pixmap().toImage().pixelColor(ray.swatch.pixmap().width() // 2,
                                                   ray.swatch.pixmap().height() // 2)
    assert red.red() > 180 and red.green() < 80 and red.blue() < 80
    QTest.mouseClick(ray, Qt.LeftButton)
    assert dlg._popup is None
    assert dlg.status_label.text() == _status(1, 1, "ray")
    assert dlg.ref_cell.lines == ("ray", "4")
    assert dlg.ref_cell.previous == "turtle_surface"
    cell = dlg.ref_cell.pixmap().toImage()
    side = cell.width()
    assert _near(cell.pixelColor(side // 2, side // 2), QColor(240, 10, 10), tol=30)
    band = max(16, side // 8)
    assert _near(cell.pixelColor(2, side - band // 2), QColor("#9467bd"))
    QTest.mouseClick(dlg.view, Qt.LeftButton, Qt.NoModifier, _CLICK)
    assert len(dlg.dots) == 1
    assert dlg.dots[0].cls == "ray"


def test_esc_closes_popup_without_change(qapp, tmp_path):
    _project(tmp_path, n=1)
    dlg = _open(qapp, tmp_path)
    pop = _popup(qapp, dlg)
    QTest.keyClick(pop, Qt.Key_Escape)
    assert dlg._popup is None
    assert dlg.status_label.text() == _status(1, 1)
    assert dlg.ref_cell.lines == ("turtle_surface", "1")
    assert dlg.ref_cell.previous == "turtle_deep"


def test_x_swaps_current_and_previous(qapp, tmp_path):
    _project(tmp_path, n=1)
    dlg = _open(qapp, tmp_path)
    QTest.keyClick(dlg, Qt.Key_X)
    assert dlg.status_label.text() == _status(1, 1)
    assert dlg.ref_cell.previous == "turtle_deep"
    QTest.keyClick(dlg, Qt.Key_5)
    assert dlg.ref_cell.lines == ("shark", "5")
    assert dlg.ref_cell.previous == "turtle_surface"
    QTest.keyPress(dlg, Qt.Key_X)
    assert dlg.status_label.text() == _status(1, 1, "turtle_surface")
    assert dlg.ref_cell.lines == ("turtle_surface", "1")
    assert dlg.ref_cell.previous == "shark"
    QTest.keyRelease(dlg, Qt.Key_X)
    assert dlg.status_label.text() == _status(1, 1, "shark")
    assert dlg.ref_cell.lines == ("shark", "5")
    assert dlg.ref_cell.previous == "turtle_surface"


def test_key_3_then_x_tap_leaves_dugong(qapp, tmp_path):
    """A tap of X after a class pick leaves that class, and the click stamps it."""
    _project(tmp_path, n=1)
    dlg = _open(qapp, tmp_path)
    QTest.keyClick(dlg, Qt.Key_3)
    QTest.keyClick(dlg, Qt.Key_X)
    assert dlg.status_label.text() == _status(1, 1, "dugong")
    assert dlg.ref_cell.lines == ("dugong", "3")
    assert dlg.ref_cell.previous == "turtle_surface"
    QTest.mouseClick(dlg.view, Qt.LeftButton, Qt.NoModifier, _CLICK)
    assert len(dlg.dots) == 1
    assert dlg.dots[0].cls == "dugong"


def test_swatch_shows_previous_class(qapp, tmp_path):
    _project(tmp_path, n=1)
    dlg = _open(qapp, tmp_path)
    QTest.keyClick(dlg, Qt.Key_3)
    assert dlg.ref_cell.previous == "turtle_surface"
    image = dlg.ref_cell.pixmap().toImage()
    assert _count_near(image, QColor("#2ca02c")) > 40
    assert _count_near(image, QColor("#1f77b4")) > _count_near(image, QColor("#2ca02c"))
    QTest.keyClick(dlg, Qt.Key_4)
    assert dlg.ref_cell.lines == ("ray", "4")
    assert dlg.ref_cell.previous == "dugong"
    image = dlg.ref_cell.pixmap().toImage()
    assert _count_near(image, QColor("#1f77b4")) > 40
    QTest.keyClick(dlg, Qt.Key_4)
    assert dlg.ref_cell.previous == "dugong"
    assert dlg.ref_cell.lines == ("ray", "4")


def test_class_and_previous_carry_to_next_slice(qapp, tmp_path):
    """Like the review brush: the chosen class and the previous class survive D."""
    _project(tmp_path, n=2)
    dlg = _open(qapp, tmp_path)
    QTest.keyClick(dlg, Qt.Key_2)
    QTest.keyClick(dlg, Qt.Key_D)
    assert dlg.status_label.text() == _status(2, 2, "turtle_deep")
    assert dlg.ref_cell.lines == ("turtle_deep", "2")
    assert dlg.ref_cell.previous == "turtle_surface"
    QTest.keyPress(dlg, Qt.Key_X)
    assert dlg.ref_cell.lines == ("turtle_surface", "1")
    QTest.keyRelease(dlg, Qt.Key_X)
    assert dlg.ref_cell.lines == ("turtle_deep", "2")


def test_default_previous_is_deep(qapp, tmp_path):
    _project(tmp_path, n=1)
    dlg = _open(qapp, tmp_path)
    assert dlg._state.cls == "turtle_surface"
    assert dlg.ref_cell.previous == "turtle_deep"


def test_hold_x_swaps_release_reverts(qapp, tmp_path):
    _project(tmp_path, n=1)
    dlg = _open(qapp, tmp_path)
    QTest.keyPress(dlg, Qt.Key_X)
    assert dlg._state.cls == "turtle_deep"
    QTest.keyRelease(dlg, Qt.Key_X)
    assert dlg._state.cls == "turtle_surface"


def test_x_autorepeat_ignored(qapp, tmp_path):
    _project(tmp_path, n=1)
    dlg = _open(qapp, tmp_path)
    QTest.keyPress(dlg, Qt.Key_X)
    repeat = QKeyEvent(QEvent.Type.KeyPress, Qt.Key_X, Qt.NoModifier, "x", True, 1)
    qapp.sendEvent(dlg, repeat)
    assert dlg._state.cls == "turtle_deep"
    QTest.keyRelease(dlg, Qt.Key_X)
    assert dlg._state.cls == "turtle_surface"


def test_x_focus_out_reverts(qapp, tmp_path):
    _project(tmp_path, n=1)
    dlg = _open(qapp, tmp_path)
    QTest.keyPress(dlg, Qt.Key_X)
    assert dlg._state.cls == "turtle_deep"
    dlg.focusOutEvent(QFocusEvent(QEvent.FocusOut))
    assert dlg._state.cls == "turtle_surface"
    QTest.keyRelease(dlg, Qt.Key_X)
    assert dlg._state.cls == "turtle_surface"


def test_click_while_x_held_uses_swapped(qapp, tmp_path):
    _project(tmp_path, n=1)
    dlg = _open(qapp, tmp_path)
    QTest.keyPress(dlg, Qt.Key_X)
    dlg._on_click(400, 400)
    QTest.keyRelease(dlg, Qt.Key_X)
    assert dlg.dots[-1].cls == "turtle_deep"


def test_pick_while_x_held_is_permanent(qapp, tmp_path):
    _project(tmp_path, n=1)
    dlg = _open(qapp, tmp_path)
    QTest.keyPress(dlg, Qt.Key_X)
    assert dlg._state.cls == "turtle_deep"
    QTest.keyClick(dlg, Qt.Key_3)
    QTest.keyRelease(dlg, Qt.Key_X)
    assert dlg._state.cls == "dugong"
    assert dlg.ref_cell.previous == "turtle_deep"


def test_advance_while_x_held_restores(qapp, tmp_path):
    _project(tmp_path, n=2)
    dlg = _open(qapp, tmp_path)
    QTest.keyPress(dlg, Qt.Key_X)
    assert dlg._state.cls == "turtle_deep"
    QTest.keyClick(dlg, Qt.Key_D)
    assert dlg.status_label.text() == _status(2, 2, "turtle_surface")
    assert dlg._state.cls == "turtle_surface"
    QTest.keyRelease(dlg, Qt.Key_X)
    assert dlg._state.cls == "turtle_surface"


def test_ctrl_drag_pans_no_dot(qapp, tmp_path):
    _project(tmp_path, n=1)
    dlg = _open(qapp, tmp_path)
    view = dlg.view
    p = QPoint(100, 80)
    before = view._ox
    QTest.mousePress(view, Qt.LeftButton, Qt.ControlModifier, p)
    QTest.mouseMove(view, p + QPoint(40, 0))
    QTest.mouseRelease(view, Qt.LeftButton, Qt.ControlModifier, p + QPoint(40, 0))
    assert view._ox == pytest.approx(before + 40)
    assert dlg.dots == ()


def test_ctrl_click_places_no_dot(qapp, tmp_path):
    _project(tmp_path, n=1)
    dlg = _open(qapp, tmp_path)
    view = dlg.view
    p = QPoint(100, 80)
    QTest.mousePress(view, Qt.LeftButton, Qt.ControlModifier, p)
    QTest.mouseRelease(view, Qt.LeftButton, Qt.ControlModifier, p)
    assert dlg.dots == ()


def test_zoom_on_centres_point(qapp, tmp_path):
    _project(tmp_path, n=1)
    dlg = _open(qapp, tmp_path)
    view = dlg.view
    view.setFixedSize(600, 600)
    qapp.processEvents()
    assert (view.width(), view.height()) == (600, 600)
    view.zoom_on(100, 200, 190)
    got = view._widget_point(100, 200)
    assert (got.x(), got.y()) == pytest.approx((300, 300), abs=0.5)
    assert view._zoom == pytest.approx(600 / 190)
