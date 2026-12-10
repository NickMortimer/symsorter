"""Adjudication window: one point at a time on the whole slice.

Opens centred on the point. One hollow ring marks it; nothing else is drawn.
Pick a class, hold X for the previous class, then click to save. Answers append
to ``adjudication.jsonl``; the last row for a point wins.
"""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QPoint, QPointF, QRect, QSize, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QVBoxLayout

from symsorter.blind.adjudication_files import (
    ANSWERS,
    AdjRow,
    append_adj_row,
    first_unanswered,
    load_adj_project,
    load_adj_rows,
)
from symsorter.ui.dot_review import (
    _CLASS_COLOR,
    _RefCell,
    _RefPopup,
    _SliceView,
    _draw_band,
    _draw_swatch,
    _load_rgb,
    _square_pixmap,
    _thumb_pixmap,
)

_DONE = "All points done"
_UNANSWERED = "\u2014"
_RING_OUTER = 14.0
_RING_INNER = 10.0
_RING_WIDTH = 2
# Animal classes take legend thumbs. not_animal and cant_tell stay plain tiles.
_THUMB_CLASSES = (
    "turtle_surface",
    "turtle_deep",
    "dugong",
    "ray",
    "shark",
    "other_animal",
)
_KEY_OF = {name: key for key, name in ANSWERS.items()}


def _answer_key(event) -> str | None:
    key = event.key()
    if Qt.Key_1 <= key <= Qt.Key_6:
        return chr(key)
    if key == Qt.Key_N:
        return "N"
    if key == Qt.Key_U:
        return "U"
    return None


class _AdjView(_SliceView):
    """The dot viewer's zoom and pan, with a hollow ring and no cell or dots.

    ``zoom_on`` is reapplied when the widget is resized, until the judge pans,
    wheel-zooms, or fits the slice. The view's size before the dialog is shown
    is not the size it has on screen.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._show_cell = False
        self._ring_xy: tuple[float, float] | None = None
        self._open_span: float | None = None
        self._applying_open_zoom = False

    def show_point(self, image, x: float, y: float) -> None:
        self._ring_xy = (float(x), float(y))
        self.set_slice(image, 0, 0, ())

    def set_done(self, text: str) -> None:
        self._open_span = None
        self._ring_xy = None
        super().set_done(text)

    def zoom_on(self, x: float, y: float, span_px: float) -> None:
        self._open_span = float(span_px)
        super().zoom_on(x, y, span_px)

    def refit(self) -> None:
        self._open_span = None
        super().refit()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self._applying_open_zoom or self._open_span is None or self._ring_xy is None:
            return
        if self.width() < 2 or self.height() < 2:
            return
        self._applying_open_zoom = True
        try:
            _SliceView.zoom_on(self, self._ring_xy[0], self._ring_xy[1], self._open_span)
        finally:
            self._applying_open_zoom = False

    def wheelEvent(self, event) -> None:  # noqa: N802
        self._open_span = None
        super().wheelEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        alt = bool(event.modifiers() & Qt.AltModifier)
        ctrl = bool(event.modifiers() & Qt.ControlModifier)
        if event.button() in (Qt.MiddleButton, Qt.RightButton) or (
            event.button() == Qt.LeftButton and (alt or ctrl)
        ):
            self._open_span = None
        super().mousePressEvent(event)

    def _draw_extra(self, painter: QPainter) -> None:
        if self._ring_xy is None or self._image.isNull():
            return
        centre = self._widget_point(*self._ring_xy)
        painter.setBrush(Qt.NoBrush)
        outer = QPen(QColor("white"))
        outer.setWidth(_RING_WIDTH)
        outer.setCosmetic(True)
        painter.setPen(outer)
        painter.drawEllipse(centre, _RING_OUTER, _RING_OUTER)
        inner = QPen(QColor("black"))
        inner.setWidth(_RING_WIDTH)
        inner.setCosmetic(True)
        painter.setPen(inner)
        painter.drawEllipse(centre, _RING_INNER, _RING_INNER)


class AdjudicationDialog(QDialog):
    """One judge's points. Opens at the first point with no saved row."""

    def __init__(self, project_dir: Path, parent=None):
        super().__init__(parent)
        self.project_dir = Path(project_dir)
        self.project = load_adj_project(self.project_dir)
        self._rows_path = self.project_dir / "adjudication.jsonl"
        self._rows = load_adj_rows(self._rows_path)
        self._index: int | None = None
        self._t0 = 0.0
        self._cls = "turtle_surface"
        self._previous = "turtle_deep"
        self._x_held = False
        self._c_held = False  # C is down: clicks save not_animal
        self._popup: _RefPopup | None = None
        legend = self.project.legend or {}
        self._thumbs = {
            name: _thumb_pixmap(self.project_dir, legend.get(name))
            for name in _THUMB_CLASSES
        }

        self.setWindowTitle("Adjudication")
        self.resize(980, 980)
        self.view = _AdjView()
        self.view.clicked.connect(self._on_click)
        self.status_label = QLabel("")
        self.status_label.setFocusPolicy(Qt.NoFocus)
        self.ref_cell = _RefCell(self)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.ref_cell, 0, Qt.AlignTop)
        row.addWidget(self.view, 1)
        layout = QVBoxLayout(self)
        layout.addLayout(row, stretch=1)
        layout.addWidget(self.status_label)
        self._open_at(first_unanswered(self.project, self._rows))

    @property
    def _current_answer(self) -> str | None:
        if self._index is None:
            return None
        row = self._rows.get(self.project.points[self._index].point)
        return None if row is None else row.answer

    def ring_pos(self) -> QPointF:
        """Image pixels of the current point. Unchanged by zoom or pan."""
        if self._index is None:
            return QPointF()
        point = self.project.points[self._index]
        return QPointF(point.x, point.y)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.setFocus()

    def open_ref_popup(self) -> _RefPopup | None:
        """Click on the reference cell: one tile per answer."""
        if self._index is None:
            return None
        self._close_popup()
        pop = _RefPopup(
            self, entries=list(ANSWERS.items()), on_pick=self.select,
        )
        self._popup = pop
        at = self.ref_cell.mapToGlobal(QPoint(0, 0))
        pop.move(at.x(), at.y())
        pop.show()
        return pop

    def select(self, key: str) -> None:
        """Choose a class for the next click. Does not save."""
        if self._index is None:
            return
        name = ANSWERS.get(key)
        if name is None:
            return
        self._close_popup()
        self._x_held = False
        if name != self._cls:
            self._previous = self._cls
            self._cls = name
        self._render_cell()

    def _on_click(self, _x: float, _y: float) -> None:
        if self._index is None:
            return
        self.answer(_KEY_OF[self.effective_class()])

    def answer(self, key: str) -> None:
        """Save ``ANSWERS[key]`` for the current point and advance."""
        if self._index is None:
            return
        name = ANSWERS.get(key)
        if name is None:
            return
        self._close_popup()
        point = self.project.points[self._index]
        row = AdjRow(
            point=point.point,
            set_uuid=self.project.set_uuid,
            adjudication_uuid=self.project.adjudication_uuid,
            judge=self.project.judge,
            answer=name,
            time=datetime.now().astimezone().isoformat(timespec="seconds"),
            seconds=max(0.0, time.monotonic() - self._t0),
        )
        append_adj_row(self._rows_path, row)
        self._rows[point.point] = row
        nxt = self._index + 1
        self._open_at(nxt if nxt < len(self.project.points) else None)

    def back(self) -> None:
        """One point back. From the done screen, the last point."""
        n = len(self.project.points)
        if n == 0:
            return
        if self._index is None:
            self._open_at(n - 1)
            return
        if self._index == 0:
            return
        self._open_at(self._index - 1)

    def _next_point(self) -> None:
        """Next point index. From the last point, the done screen. No row is written."""
        if self._index is None:
            return
        nxt = self._index + 1
        self._open_at(nxt if nxt < len(self.project.points) else None)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        mods = event.modifiers()
        if mods & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier):
            super().keyPressEvent(event)
            return
        if event.key() == Qt.Key_F:
            self.view.refit()
            return
        if event.key() == Qt.Key_Z or event.key() == Qt.Key_Left:
            if not event.isAutoRepeat():
                self.back()
            return
        if event.key() == Qt.Key_Right:
            if not event.isAutoRepeat():
                self._next_point()
            return
        if event.key() == Qt.Key_C:
            if not event.isAutoRepeat():
                self.hold_not_animal(True)
            return
        if event.key() == Qt.Key_X:
            if event.isAutoRepeat() or (mods & Qt.ShiftModifier):
                return
            if not self._x_held:
                self._swap_class()
                self._x_held = True
            return
        key = _answer_key(event)
        if key is not None:
            if not event.isAutoRepeat():
                self.select(key)
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key_C and not event.isAutoRepeat():
            self.hold_not_animal(False)
            return
        if event.key() == Qt.Key_X and not event.isAutoRepeat() and self._x_held:
            self._x_held = False
            self._swap_class()
            return
        super().keyReleaseEvent(event)

    def focusOutEvent(self, event) -> None:  # noqa: N802
        self.hold_not_animal(False)
        if self._x_held:
            self._x_held = False
            self._swap_class()
        super().focusOutEvent(event)

    def _close_popup(self) -> None:
        if self._popup is not None:
            self._popup.close()

    def _status_text(self) -> str:
        if self._index is None:
            return _DONE
        name = self._current_answer or _UNANSWERED
        return f"point {self._index + 1} / {len(self.project.points)} · answer: {name}"

    def effective_class(self) -> str:
        """What a click saves now: not_animal while C is held, else the current class."""
        return "not_animal" if self._c_held else self._cls

    def hold_not_animal(self, on: bool) -> None:
        """C down / up: clicks save not_animal while it is held. The picked class is kept."""
        if on != self._c_held:
            self._c_held = on
            self._render_cell()

    def _swap_class(self) -> None:
        """X: the current and previous class trade places."""
        if self._index is None:
            return
        self._cls, self._previous = self._previous, self._cls
        self._render_cell()

    def _render_cell(self) -> None:
        # setFixedSize runs from _RefCell.__init__, before this attribute exists.
        cell = getattr(self, "ref_cell", None)
        if cell is None:
            return
        size = cell.size() - QSize(6, 6)
        side = max(1, min(size.width(), size.height())) if size.width() > 1 else 160
        name = self.effective_class()
        key = _KEY_OF[name]
        color = _CLASS_COLOR.get(name, QColor("white"))
        pm = _square_pixmap(color, self._thumbs.get(name), side)
        band = max(16, side // 8)
        painter = QPainter(pm)
        _draw_band(painter, QRect(0, 0, side, band), f"{name} · {key}", True)
        _draw_band(
            painter, QRect(0, side - band, side, band), name.replace("_", " "), True, color,
        )
        previous = self._cls if self._c_held else self._previous  # held C: the class release returns to
        if previous:
            sw = max(24, side // 3)
            _draw_swatch(
                painter,
                QRect(side - sw - 3, side - band - sw // 2 - 3, sw, sw // 2),
                previous,
                _CLASS_COLOR.get(previous, QColor("white")),
            )
        painter.end()
        cell.setPixmap(pm)
        cell.lines = (name, key)
        cell.previous = previous
        extra = f" (X: {previous})" if previous else ""
        cell.setToolTip(f"{name} · {key}{extra} · click: pick a class")

    def _open_at(self, index: int | None) -> None:
        self._close_popup()
        # A click while X is held opens the next point on the class from before the hold.
        if self._x_held:
            self._swap_class()
            self._x_held = False
        self._t0 = time.monotonic()
        if index is None:
            self._index = None
            self.view.set_done(_DONE)
            self.status_label.setText(_DONE)
            self._render_cell()
            return
        self._index = index
        point = self.project.points[index]
        image = _load_rgb(self.project_dir / point.image)
        self.view.show_point(image, point.x, point.y)
        self.view.zoom_on(point.x, point.y, 190)
        self.status_label.setText(self._status_text())
        self._render_cell()
