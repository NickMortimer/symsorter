"""Dot review window: the reviewer's own dots on a blind slice.

No outlines, scores, strata, or file names. Rows append to ``review.jsonl``.
"""
from __future__ import annotations

import time
from pathlib import Path

from PIL import Image
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QDialog, QLabel, QVBoxLayout, QWidget

from symsorter.blind.dots import (
    KEYS,
    Dot,
    DotState,
    append_row,
    first_not_done,
    load_project,
    load_rows,
)

_CLASS_COLOR = {
    "turtle_surface": QColor("#2ca02c"),
    "turtle_deep": QColor("#145a32"),
    "dugong": QColor("#1f77b4"),
    "ray": QColor("#9467bd"),
    "shark": QColor("#4d4d4d"),
    "other_animal": QColor("#ff7f0e"),
    "unsure": QColor("#d4a017"),
}
_KEY_OF = {name: key for key, name in KEYS.items()}
_RING_PX = 8.0
_DONE = "All slices done"


def _load_rgb(path: Path) -> QImage:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        data = rgb.tobytes()
        w, h = rgb.size
        return QImage(data, w, h, w * 3, QImage.Format_RGB888).copy()


def _status_text(k: int, n: int, cls: str) -> str:
    return f"slice {k} / {n} · class: {cls}"


class _SliceView(QWidget):
    """752 image scaled to fit, cell box, and class-coloured rings."""

    clicked = Signal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(480, 480)
        self.setFocusPolicy(Qt.NoFocus)
        self._image = QImage()
        self._margin = 64
        self._cell = 624
        self._dots: tuple[Dot, ...] = ()
        self._done = ""

    def set_slice(
        self, image: QImage, margin: int, cell: int, dots: tuple[Dot, ...]
    ) -> None:
        self._image = image
        self._margin = margin
        self._cell = cell
        self._dots = dots
        self._done = ""
        self.update()

    def set_dots(self, dots: tuple[Dot, ...]) -> None:
        self._dots = dots
        self.update()

    def set_done(self, text: str) -> None:
        self._image = QImage()
        self._dots = ()
        self._done = text
        self.update()

    def _fit(self) -> QRectF | None:
        if self._image.isNull():
            return None
        iw, ih = self._image.width(), self._image.height()
        w, h = self.width(), self.height()
        if iw <= 0 or ih <= 0 or w <= 0 or h <= 0:
            return None
        scale = min(w / iw, h / ih)
        dw, dh = iw * scale, ih * scale
        return QRectF((w - dw) / 2.0, (h - dh) / 2.0, dw, dh)

    def to_image(self, point: QPointF) -> QPointF:
        rect = self._fit()
        if rect is None or rect.width() <= 0 or rect.height() <= 0:
            return QPointF()
        x = (point.x() - rect.x()) / rect.width() * self._image.width()
        y = (point.y() - rect.y()) / rect.height() * self._image.height()
        return QPointF(x, y)

    def _to_widget(self, x: float, y: float, rect: QRectF) -> QPointF:
        iw, ih = self._image.width(), self._image.height()
        return QPointF(
            rect.x() + x / iw * rect.width(),
            rect.y() + y / ih * rect.height(),
        )

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton and not self._image.isNull():
            pt = self.to_image(event.position())
            inside = (
                0 <= pt.x() < self._image.width() and 0 <= pt.y() < self._image.height()
            )
            if inside:
                self.clicked.emit(pt.x(), pt.y())
                return
        super().mousePressEvent(event)

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(20, 20, 20))
        if self._done:
            painter.setPen(QColor("white"))
            painter.drawText(self.rect(), Qt.AlignCenter, self._done)
            return
        rect = self._fit()
        if rect is None:
            return
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
        painter.drawImage(rect, self._image)
        self._draw_cell(painter, rect)
        painter.setRenderHint(QPainter.Antialiasing, True)
        for dot in self._dots:
            self._draw_dot(painter, rect, dot)

    def _draw_cell(self, painter: QPainter, rect: QRectF) -> None:
        x0, y0 = self._to_widget(self._margin, self._margin, rect).toTuple()
        x1, y1 = self._to_widget(
            self._margin + self._cell, self._margin + self._cell, rect
        ).toTuple()
        pen = QPen(QColor("white"))
        pen.setWidth(1)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(QRectF(x0, y0, x1 - x0, y1 - y0))

    def _draw_dot(self, painter: QPainter, rect: QRectF, dot: Dot) -> None:
        centre = self._to_widget(dot.x, dot.y, rect)
        scale = rect.width() / self._image.width()
        radius = _RING_PX * scale
        color = _CLASS_COLOR.get(dot.cls, QColor("white"))
        pen = QPen(color)
        pen.setWidth(2)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawEllipse(centre, radius, radius)
        painter.setFont(QFont())
        painter.drawText(
            QPointF(centre.x() + radius + 3, centre.y() - 2),
            _KEY_OF.get(dot.cls, ""),
        )


class DotReviewDialog(QDialog):
    """One reviewer's slices. Starts at the first slice with no saved row."""

    def __init__(self, project_dir: Path, parent=None):
        super().__init__(parent)
        self.project_dir = Path(project_dir)
        self.project = load_project(self.project_dir)
        self._rows_path = self.project_dir / "review.jsonl"
        self._rows = load_rows(self._rows_path)
        self._state: DotState | None = None
        self._index: int | None = None
        self._t0 = 0.0

        self.setWindowTitle("Dot review")
        self.resize(900, 940)
        self.view = _SliceView()
        self.view.clicked.connect(self._on_click)
        self.status_label = QLabel("")
        self.status_label.setFocusPolicy(Qt.NoFocus)
        layout = QVBoxLayout(self)
        layout.addWidget(self.view, stretch=1)
        layout.addWidget(self.status_label)
        self._open_at(first_not_done(self.project, self._rows))

    @property
    def dots(self) -> tuple[Dot, ...]:
        return self._state.dots if self._state is not None else ()

    def to_image(self, point: QPointF) -> QPointF:
        """Map a point in ``view`` widget coordinates to image pixels."""
        return self.view.to_image(point)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.setFocus()

    def _open_at(self, index: int | None) -> None:
        if index is None:
            self._state = None
            self._index = None
            self.view.set_done(_DONE)
            self.status_label.setText(_DONE)
            return
        sid = self.project.slices[index]
        self._index = index
        self._state = DotState(sid)
        self._t0 = time.monotonic()
        image = _load_rgb(self.project_dir / "images" / f"{sid}.jpg")
        self.view.set_slice(image, self.project.margin_px, self.project.slice_px, ())
        self.status_label.setText(
            _status_text(index + 1, len(self.project.slices), self._state.cls)
        )

    def _on_click(self, x: float, y: float) -> None:
        if self._state is None:
            return
        self._state.click(x, y)
        self.view.set_dots(self._state.dots)

    def _class_key(self, event) -> str | None:
        key = event.key()
        if Qt.Key_1 <= key <= Qt.Key_6:
            return chr(key)
        if key == Qt.Key_U:
            return "U"
        return None

    def keyPressEvent(self, event) -> None:  # noqa: N802
        mods = event.modifiers()
        if mods & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier):
            super().keyPressEvent(event)
            return
        if self._state is None:
            super().keyPressEvent(event)
            return
        cls = self._class_key(event)
        index = self._index
        if cls is not None and index is not None:
            self._state.set_class(cls)
            self.status_label.setText(
                _status_text(index + 1, len(self.project.slices), self._state.cls)
            )
            return
        if event.key() == Qt.Key_Z:
            self._state.undo()
            self.view.set_dots(self._state.dots)
            return
        if event.key() == Qt.Key_D:
            if event.isAutoRepeat():
                return
            self._save_and_advance()
            return
        super().keyPressEvent(event)

    def _save_and_advance(self) -> None:
        state, index = self._state, self._index
        if state is None or index is None:
            return
        seconds = time.monotonic() - self._t0
        row = state.row(
            self.project.set_uuid,
            self.project.review_uuid,
            self.project.reviewer,
            seconds,
        )
        append_row(self._rows_path, row)
        self._rows[row.slice] = row
        nxt = index + 1
        self._open_at(nxt if nxt < len(self.project.slices) else None)
