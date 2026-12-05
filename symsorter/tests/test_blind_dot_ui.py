"""Dot review window: class keys, clicks in image pixels, save and resume."""
import pytest
from PIL import Image
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLabel

import symsorter.ui.slice_review as sr
from symsorter.blind.dots import DotProject, DotRow, append_row, load_rows, save_project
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
    assert row.review_uuid == "rev-1" and row.reviewer == "ada"
    assert 0 <= row.seconds < 30
    assert len(row.dots) == 1 and row.dots[0].cls == "dugong"
    assert (row.dots[0].x, row.dots[0].y) == pytest.approx(
        (mapped.x(), mapped.y()), abs=0.01
    )
    assert dlg.status_label.text() == _status(2, 3)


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
