"""Adjudication window: one ring on a slice, answers advance, Z steps back."""
import pytest
from PIL import Image
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLabel

import symsorter.ui.slice_review as sr
from symsorter.blind.adjudication_files import (
    ANSWERS,
    AdjPoint,
    AdjProject,
    AdjRow,
    append_adj_row,
    load_adj_rows,
    save_adj_project,
)
from symsorter.outline.edit_geom import fit_view
from symsorter.ui.adjudication import AdjudicationDialog
from symsorter.ui.slice_review import open_slice_project_dialog

_GREY = (128, 128, 128)
_CANVAS = QColor(20, 20, 20)
_RING_LIMIT = 17.0  # outer radius 14 px plus the pen


def _status(k, n, answer="—"):
    return f"point {k} / {n} · answer: {answer}"


def _project(tmp_path, n=3, answered=0, xs=None, ys=None, color=(12, 40, 70),
             legend=None):
    images = tmp_path / "images"
    images.mkdir()
    points = []
    for i in range(n):
        rel = f"images/leak-frame-{i}.png"
        x = 100.0 + 10 * i if xs is None else xs[i]
        y = 200.0 if ys is None else ys[i]
        Image.new("RGB", (752, 752), color).save(images / f"leak-frame-{i}.png")
        points.append(AdjPoint(f"pt-{i}", rel, float(x), float(y)))
    if legend is None:
        legend = {name: None for name in ANSWERS.values()}
    project = AdjProject("set-1", "adj-1", "nick", tuple(points), legend)
    save_adj_project(tmp_path, project)
    for i in range(answered):
        append_adj_row(
            tmp_path / "adjudication.jsonl",
            AdjRow(
                points[i].point, "set-1", "adj-1", "nick", "ray",
                "2026-12-06T00:00:00+08:00", 1.0,
            ),
        )
    return project


def _open(qapp, path, view=400):
    dlg = AdjudicationDialog(path)
    dlg.show()
    dlg.view.setFixedSize(view, view)
    qapp.processEvents()
    assert (dlg.view.width(), dlg.view.height()) == (view, view)
    return dlg


def _texts(dlg):
    labels = " ".join(w.text() for w in dlg.findChildren(QLabel))
    return f"{dlg.windowTitle()} {labels}"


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


def _render(widget) -> QImage:
    image = QImage(widget.size(), QImage.Format_ARGB32)
    image.fill(_CANVAS)
    painter = QPainter(image)
    try:
        widget.render(painter, QPoint())
    finally:
        painter.end()
    return image


def _near(colour, expected, tol=12) -> bool:
    return (
        abs(colour.red() - expected.red()) <= tol
        and abs(colour.green() - expected.green()) <= tol
        and abs(colour.blue() - expected.blue()) <= tol
    )


def test_opens_at_first_unanswered(qapp, tmp_path):
    _project(tmp_path, n=3, answered=1)
    dlg = _open(qapp, tmp_path)
    assert dlg.status_label.text() == _status(2, 3)


def test_answer_saves_and_advances(qapp, tmp_path):
    project = _project(tmp_path, n=3)
    dlg = _open(qapp, tmp_path)
    assert dlg.status_label.text() == _status(1, 3)
    QTest.keyClick(dlg, Qt.Key_3)
    rows = load_adj_rows(tmp_path / "adjudication.jsonl")
    point = project.points[0]
    assert list(rows) == [point.point]
    row = rows[point.point]
    assert row.answer == "dugong"
    assert row.set_uuid == "set-1"
    assert row.adjudication_uuid == "adj-1"
    assert row.judge == "nick"
    assert row.time
    assert 0 <= row.seconds < 30
    assert dlg.status_label.text() == _status(2, 3)
    assert (dlg.ring_pos().x(), dlg.ring_pos().y()) == pytest.approx(
        (project.points[1].x, project.points[1].y)
    )


def test_z_back_and_reanswer_last_wins(qapp, tmp_path):
    project = _project(tmp_path, n=2)
    dlg = _open(qapp, tmp_path)
    QTest.keyClick(dlg, Qt.Key_1)
    assert dlg.status_label.text() == _status(2, 2)
    dlg.back()
    assert dlg.status_label.text() == _status(1, 2, "turtle_surface")
    dlg.answer("2")
    rows = load_adj_rows(tmp_path / "adjudication.jsonl")
    assert rows[project.points[0].point].answer == "turtle_deep"
    text = (tmp_path / "adjudication.jsonl").read_text(encoding="utf-8")
    assert text.count("turtle_surface") == 1
    assert text.count("turtle_deep") == 1
    QTest.keyClick(dlg, Qt.Key_4)
    assert dlg.status_label.text() == "All points done"
    QTest.keyClick(dlg, Qt.Key_Z)
    assert dlg.status_label.text() == _status(2, 2, "ray")
    QTest.keyClick(dlg, Qt.Key_5)
    rows = load_adj_rows(tmp_path / "adjudication.jsonl")
    assert rows[project.points[0].point].answer == "turtle_deep"
    assert rows[project.points[1].point].answer == "shark"
    assert dlg.status_label.text() == "All points done"


def test_n_and_u_answers(qapp, tmp_path):
    project = _project(tmp_path, n=2)
    dlg = _open(qapp, tmp_path)
    QTest.keyClick(dlg, Qt.Key_N)
    rows = load_adj_rows(tmp_path / "adjudication.jsonl")
    assert rows[project.points[0].point].answer == "not_animal"
    assert dlg.status_label.text() == _status(2, 2)
    QTest.keyClick(dlg, Qt.Key_U)
    rows = load_adj_rows(tmp_path / "adjudication.jsonl")
    assert rows[project.points[1].point].answer == "cant_tell"
    assert dlg.status_label.text() == "All points done"


def test_ring_at_point_after_zoom(qapp, tmp_path):
    project = _project(tmp_path, n=1, xs=[120.5], ys=[340.25])
    dlg = _open(qapp, tmp_path)
    assert (dlg.ring_pos().x(), dlg.ring_pos().y()) == pytest.approx((120.5, 340.25))
    _wheel(dlg.view, QPointF(80, 30), 120)
    assert (dlg.ring_pos().x(), dlg.ring_pos().y()) == pytest.approx((120.5, 340.25))
    assert (dlg.ring_pos().x(), dlg.ring_pos().y()) == pytest.approx(
        (project.points[0].x, project.points[0].y)
    )


def test_nothing_but_ring_drawn(qapp, tmp_path):
    _project(tmp_path, n=1, xs=[376.0], ys=[376.0], color=_GREY)
    dlg = _open(qapp, tmp_path, view=400)
    dlg.view.repaint()
    image = _render(dlg.view)
    zoom, ox, oy = fit_view(view_w=400, view_h=400, img_w=752, img_h=752)
    wx = ox + 376.0 * zoom
    wy = oy + 376.0 * zoom
    slice_grey = QColor(*_GREY)
    white = black = 0
    for y in range(image.height()):
        for x in range(image.width()):
            colour = image.pixelColor(x, y)
            if _near(colour, slice_grey) or _near(colour, _CANVAS):
                continue
            assert (x - wx) ** 2 + (y - wy) ** 2 <= _RING_LIMIT ** 2
            if colour.red() > 200 and colour.green() > 200 and colour.blue() > 200:
                white += 1
            if colour.red() < 40 and colour.green() < 40 and colour.blue() < 40:
                black += 1
    assert white > 0 and black > 0
    centre = image.pixelColor(int(round(wx)), int(round(wy)))
    assert _near(centre, slice_grey)


def test_title_has_no_file_names(qapp, tmp_path):
    project = _project(tmp_path, n=3, answered=1)
    dlg = _open(qapp, tmp_path)
    assert dlg.windowTitle() == "Adjudication"
    text = _texts(dlg)
    for point in project.points:
        assert point.image not in text
        assert "leak-frame-" not in text
    assert "images" not in text
    assert str(tmp_path) not in text


def test_routes_from_open_slice_project(qapp, tmp_path, monkeypatch):
    _project(tmp_path, n=3, answered=1)
    monkeypatch.setattr(
        sr, "_ask_settings", lambda *a, **k: pytest.fail("must not ask")
    )
    sr._OPEN.clear()
    dlg = open_slice_project_dialog(None, tmp_path)
    try:
        assert isinstance(dlg, AdjudicationDialog)
        assert dlg.isVisible()
        assert dlg.windowTitle() == "Adjudication"
        assert dlg.status_label.text() == _status(2, 3)
        assert open_slice_project_dialog(None, tmp_path) is dlg
        assert "leak-frame-" not in _texts(dlg)
    finally:
        dlg.close()
        sr._OPEN.clear()


def test_popup_eight_tiles_plain_for_n_and_u(qapp, tmp_path):
    legend_dir = tmp_path / "legend"
    legend_dir.mkdir()
    Image.new("RGB", (40, 20), (240, 10, 10)).save(legend_dir / "dugong.png")
    Image.new("RGB", (40, 20), (10, 240, 10)).save(legend_dir / "not_animal.png")
    legend = {name: None for name in ANSWERS.values()}
    legend["dugong"] = "legend/dugong.png"
    legend["not_animal"] = "legend/not_animal.png"
    project = _project(tmp_path, n=1, legend=legend)
    dlg = _open(qapp, tmp_path)
    QTest.mouseClick(dlg.ref_cell, Qt.LeftButton)
    qapp.processEvents()
    pop = dlg._popup
    assert pop is not None and pop.isVisible()
    tiles = pop.tiles
    assert [tile.key for tile in tiles] == ["1", "2", "3", "4", "5", "6", "N", "U"]
    assert [tile.class_name for tile in tiles] == list(ANSWERS.values())
    by_name = {tile.class_name: tile for tile in tiles}
    assert not by_name["dugong"].plain
    assert by_name["not_animal"].plain
    assert by_name["cant_tell"].plain
    red = by_name["dugong"].swatch.pixmap().toImage().pixelColor(48, 48)
    assert red.red() > 180 and red.green() < 80
    QTest.mouseClick(by_name["ray"], Qt.LeftButton)
    qapp.processEvents()
    rows = load_adj_rows(tmp_path / "adjudication.jsonl")
    assert rows[project.points[0].point].answer == "ray"
    assert dlg.status_label.text() == "All points done"
    assert dlg._popup is None
