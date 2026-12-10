"""Outline viewer must not throw away an in-progress drawing or unsaved edits."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QKeySequence, QMouseEvent, QShortcut
from PySide6.QtWidgets import QApplication, QMessageBox, QPushButton

from symsorter.ui.frame_settings import FrameSettings
from symsorter.ui.outline_dialog import OutlineCanvas, OutlineViewerDialog

_SQUARE = [[20.0, 20.0], [160.0, 20.0], [160.0, 160.0], [20.0, 160.0]]
_LASSO_CLICKS = ((30.0, 40.0), (90.0, 45.0), (130.0, 100.0), (60.0, 150.0))


def _dialog(tmp_path: Path) -> OutlineViewerDialog:
    thumb = tmp_path / "outline.jpg"
    Image.new("RGB", (200, 200), color=(10, 20, 30)).save(thumb)
    thumb.with_suffix(".json").write_text(
        json.dumps(
            {
                "version": "5.0.1",
                "flags": {},
                "shapes": [
                    {
                        "label": "turtle",
                        "shape_type": "polygon",
                        "points": [list(p) for p in _SQUARE],
                        "flags": {},
                    }
                ],
                "imagePath": thumb.name,
                "imageData": None,
                "imageHeight": 200,
                "imageWidth": 200,
            }
        ),
        encoding="utf-8",
    )
    dialog = OutlineViewerDialog(
        None,
        entries=[(thumb, thumb.name)],
        start_index=0,
        display_size=200,
        frame_settings=FrameSettings(),
    )
    assert len(dialog._polygons) == 1
    return dialog


def _show(dialog: OutlineViewerDialog) -> None:
    dialog.show()
    QApplication.processEvents()


def _mouse(
    kind: QEvent.Type,
    pos: QPointF,
    button: Qt.MouseButton,
    buttons: Qt.MouseButton,
) -> QMouseEvent:
    return QMouseEvent(kind, pos, pos, button, buttons, Qt.NoModifier)


def _click(canvas: OutlineCanvas, ix: float, iy: float) -> None:
    pos = QPointF(canvas._ox + ix * canvas._zoom, canvas._oy + iy * canvas._zoom)
    canvas.mousePressEvent(
        _mouse(QEvent.MouseButtonPress, pos, Qt.LeftButton, Qt.LeftButton)
    )
    canvas.mouseReleaseEvent(
        _mouse(QEvent.MouseButtonRelease, pos, Qt.LeftButton, Qt.NoButton)
    )


def _pan(canvas: OutlineCanvas, pos: QPointF) -> None:
    moved = QPointF(pos.x() + 30.0, pos.y() + 18.0)
    canvas.mousePressEvent(
        _mouse(QEvent.MouseButtonPress, pos, Qt.RightButton, Qt.RightButton)
    )
    canvas.mouseMoveEvent(
        _mouse(QEvent.MouseMove, moved, Qt.NoButton, Qt.RightButton)
    )
    canvas.mouseReleaseEvent(
        _mouse(QEvent.MouseButtonRelease, moved, Qt.RightButton, Qt.NoButton)
    )


def _shortcut(dialog: OutlineViewerDialog, key: str) -> QShortcut:
    target = QKeySequence(key)
    for shortcut in dialog.findChildren(QShortcut):
        if shortcut.key() == target:
            return shortcut
    raise AssertionError(f"missing shortcut {key}")


def _close_button(dialog: OutlineViewerDialog) -> QPushButton:
    buttons = [b for b in dialog.findChildren(QPushButton) if b.text() == "Close"]
    assert len(buttons) == 1
    return buttons[0]


def _mark_dirty(dialog: OutlineViewerDialog) -> None:
    dialog._polygons[0]["points"][0][0] += 5.0
    dialog.canvas.polygonsChanged.emit()
    assert dialog._dirty is True


def _track_leave(dialog: OutlineViewerDialog, monkeypatch, answers: list):
    questions: list = []
    confirms: list[bool] = []
    original = dialog._confirm_leave_if_dirty

    def question(*_args, **_kwargs):
        questions.append(answers[len(questions)])
        return questions[-1]

    def confirm() -> bool:
        confirms.append(True)
        return original()

    monkeypatch.setattr("symsorter.ui.outline_dialog.QMessageBox.question", question)
    monkeypatch.setattr(dialog, "_confirm_leave_if_dirty", confirm)
    return questions, confirms


def test_backspace_in_lasso_pops_point_not_polygon(qapp, tmp_path: Path) -> None:
    dialog = _dialog(tmp_path)
    _show(dialog)
    dialog._select_tool(dialog.radio_lasso)
    for ix, iy in _LASSO_CLICKS:
        _click(dialog.canvas, ix, iy)
    assert len(dialog.canvas._lasso) == 4
    assert len(dialog._polygons) == 1

    _shortcut(dialog, "Backspace").activated.emit()

    assert len(dialog.canvas._lasso) == 3
    assert len(dialog._polygons) == 1
    assert dialog._dirty is False
    dialog.close()


def test_pan_release_keeps_half_drawn_lasso(qapp, tmp_path: Path) -> None:
    dialog = _dialog(tmp_path)
    _show(dialog)
    dialog._select_tool(dialog.radio_lasso)
    for ix, iy in _LASSO_CLICKS[:3]:
        _click(dialog.canvas, ix, iy)
    assert len(dialog.canvas._lasso) == 3

    _pan(dialog.canvas, QPointF(40.0, 40.0))

    assert len(dialog.canvas._lasso) == 3
    assert dialog.canvas.cursor().shape() == Qt.CrossCursor
    assert len(dialog._polygons) == 1
    assert dialog._dirty is False
    dialog.close()


def test_pan_release_keeps_box_origin(qapp, tmp_path: Path) -> None:
    dialog = _dialog(tmp_path)
    _show(dialog)
    dialog._select_tool(dialog.radio_box)
    origin = QPointF(50.0, 60.0)
    dialog.canvas.mousePressEvent(
        _mouse(QEvent.MouseButtonPress, origin, Qt.LeftButton, Qt.LeftButton)
    )
    kept = dialog.canvas._box_origin
    assert kept is not None

    _pan(dialog.canvas, QPointF(80.0, 90.0))

    assert dialog.canvas._box_origin == kept
    assert dialog.canvas.mode == "box"
    assert dialog.canvas.cursor().shape() == Qt.CrossCursor
    dialog.close()


def test_escape_with_unsaved_edits_asks(qapp, tmp_path: Path, monkeypatch) -> None:
    dialog = _dialog(tmp_path)
    _show(dialog)
    _mark_dirty(dialog)
    questions, confirms = _track_leave(
        dialog, monkeypatch, [QMessageBox.Cancel, QMessageBox.Discard]
    )

    _shortcut(dialog, "Esc").activated.emit()
    assert dialog.isVisible()
    assert questions == [QMessageBox.Cancel]
    assert len(confirms) == 1

    _shortcut(dialog, "Esc").activated.emit()
    assert not dialog.isVisible()
    assert questions == [QMessageBox.Cancel, QMessageBox.Discard]
    assert len(confirms) == 2


def test_close_button_with_unsaved_edits_asks(
    qapp, tmp_path: Path, monkeypatch
) -> None:
    dialog = _dialog(tmp_path)
    _show(dialog)
    _mark_dirty(dialog)
    questions, confirms = _track_leave(
        dialog, monkeypatch, [QMessageBox.Cancel, QMessageBox.Discard]
    )

    _close_button(dialog).click()
    assert dialog.isVisible()
    assert questions == [QMessageBox.Cancel]
    assert len(confirms) == 1

    _close_button(dialog).click()
    assert not dialog.isVisible()
    assert questions == [QMessageBox.Cancel, QMessageBox.Discard]
    assert len(confirms) == 2


def test_window_close_with_unsaved_edits_asks(
    qapp, tmp_path: Path, monkeypatch
) -> None:
    dialog = _dialog(tmp_path)
    _show(dialog)
    _mark_dirty(dialog)
    questions, confirms = _track_leave(
        dialog, monkeypatch, [QMessageBox.Cancel, QMessageBox.Discard]
    )

    dialog.close()
    assert dialog.isVisible()
    assert questions == [QMessageBox.Cancel]
    assert len(confirms) == 1

    dialog.close()
    assert not dialog.isVisible()
    assert questions == [QMessageBox.Cancel, QMessageBox.Discard]
    assert len(confirms) == 2


def test_close_after_save_does_not_ask(qapp, tmp_path: Path, monkeypatch) -> None:
    dialog = _dialog(tmp_path)
    _show(dialog)
    _mark_dirty(dialog)
    assert dialog.save_current() is True
    assert dialog._dirty is False
    questions, confirms = _track_leave(dialog, monkeypatch, [])

    dialog.close()

    assert questions == []
    assert len(confirms) == 1
    assert not dialog.isVisible()


def test_delete_with_no_lasso_still_deletes_selected_polygon(
    qapp, tmp_path: Path
) -> None:
    dialog = _dialog(tmp_path)
    _show(dialog)
    assert dialog.canvas.mode == "edit"
    assert dialog.canvas._lasso == []
    assert len(dialog._polygons) == 1

    _shortcut(dialog, "Delete").activated.emit()

    assert dialog._polygons == []
    assert dialog._dirty is True
    dialog._dirty = False
    dialog.close()
