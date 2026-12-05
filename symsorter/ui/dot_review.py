"""Dot review window: the reviewer's own dots on a blind slice.

No outlines, scores, strata, or file names. Rows append to ``review.jsonl``.
Wheel zoom and drag-pan match the outline canvas. A legend under the image
shows each class.
"""
from __future__ import annotations

import time
from pathlib import Path

from PIL import Image
from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap, QWheelEvent
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QLabel,
    QLayout,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from symsorter.blind.dots import (
    KEYS,
    Dot,
    DotState,
    append_row,
    first_not_done,
    load_project,
    load_rows,
)
from symsorter.outline.edit_geom import fit_view, zoom_at_pointer

_CLASS_COLOR = {
    "turtle_surface": QColor("#2ca02c"),
    "turtle_deep": QColor("#145a32"),
    "dugong": QColor("#1f77b4"),
    "ray": QColor("#9467bd"),
    "shark": QColor("#4d4d4d"),
    "other_animal": QColor("#ff7f0e"),
    "unsure": QColor("#d4a017"),
}
_DOT_RADIUS = 7.0
_RING_WIDTH = 2
_ZOOM_STEP = 1.15  # same step as OutlineCanvas.wheelEvent
_DONE = "All slices done"


def _load_rgb(path: Path) -> QImage:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        data = rgb.tobytes()
        w, h = rgb.size
        return QImage(data, w, h, w * 3, QImage.Format_RGB888).copy()


def _status_text(k: int, n: int, cls: str) -> str:
    return f"slice {k} / {n} · class: {cls}"


def _thumb_pixmap(project_dir: Path, rel: str | None) -> QPixmap | None:
    if not rel:
        return None
    path = project_dir / rel
    if not path.is_file():
        return None
    image = _load_rgb(path)
    if image.isNull():
        return None
    return QPixmap.fromImage(image)


class _FlowLayout(QLayout):
    """One wrapping row of legend tiles."""

    def __init__(self, spacing: int = 8):
        super().__init__()
        self.setContentsMargins(0, 4, 0, 4)
        self._spacing = spacing
        self._items: list = []

    def addItem(self, item) -> None:  # noqa: N802
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):  # noqa: N802
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def takeAt(self, index: int):  # noqa: N802
        if 0 <= index < len(self._items):
            return self._items.pop(index)
        return None

    def expandingDirections(self):  # noqa: N802
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self._arrange(QRect(0, 0, width, 0), test=True)

    def setGeometry(self, rect) -> None:  # noqa: N802
        super().setGeometry(rect)
        self._arrange(rect, test=False)

    def sizeHint(self) -> QSize:  # noqa: N802
        margins = self.contentsMargins()
        width = margins.left() + margins.right()
        height = 0
        for item in self._items:
            hint = item.sizeHint()
            width += hint.width() + self._spacing
            height = max(height, hint.height())
        if self._items:
            width -= self._spacing
        return QSize(max(width, 1), max(height + margins.top() + margins.bottom(), 1))

    def minimumSize(self) -> QSize:  # noqa: N802
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        return size + QSize(margins.left() + margins.right(), margins.top() + margins.bottom())

    def _arrange(self, rect: QRect, test: bool) -> int:
        margins = self.contentsMargins()
        space = self._spacing
        x = rect.x() + margins.left()
        y = rect.y() + margins.top()
        line_h = 0
        right = rect.right() - margins.right()
        origin = rect.x() + margins.left()
        for item in self._items:
            hint = item.sizeHint()
            w, h = hint.width(), hint.height()
            if x + w > right + 1 and x > origin:
                x = origin
                y += line_h + space
                line_h = 0
            if not test:
                item.setGeometry(QRect(x, y, w, h))
            x += w + space
            line_h = max(line_h, h)
        return y + line_h + margins.bottom() - rect.y()


class _LegendBar(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._flow = _FlowLayout()
        self.setLayout(self._flow)
        policy = QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self._flow.heightForWidth(width)


class _LegendTile(QFrame):
    """96 px thumb, class name, then the key letter. A plain swatch if there is no thumb."""

    clicked = Signal(str)

    def __init__(self, key: str, name: str, color: QColor, pixmap: QPixmap | None):
        super().__init__()
        self.key = key
        self.class_name = name
        self.plain = pixmap is None
        self.current = False
        self.setObjectName("legendTile")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(2)
        self.swatch = QLabel()
        self.swatch.setFixedSize(96, 96)
        if pixmap is None:
            shown = QPixmap(96, 96)
            shown.fill(color)
        else:
            shown = pixmap.scaled(96, 96, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        self.swatch.setPixmap(shown)
        self.name_label = QLabel(name)
        self.name_label.setAlignment(Qt.AlignHCenter)
        self.name_label.setWordWrap(True)
        self.name_label.setFixedWidth(96)
        self.letter_label = QLabel(key)
        self.letter_label.setAlignment(Qt.AlignHCenter)
        layout.addWidget(self.swatch)
        layout.addWidget(self.name_label)
        layout.addWidget(self.letter_label)
        for child in (self.swatch, self.name_label, self.letter_label):
            child.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.set_current(False)

    def set_current(self, on: bool) -> None:
        self.current = on
        border = "#f0c000" if on else "#333333"
        self.setStyleSheet(
            f"QFrame#legendTile {{ border: 3px solid {border}; background: #1c1c1c; }}"
            "QFrame#legendTile QLabel { color: white; }"
        )

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            self.clicked.emit(self.key)
            return
        super().mousePressEvent(event)


class _SliceView(QWidget):
    """752 image fitted to the widget, with wheel zoom and drag pan.

    Zoom and pan use the same helpers and the same gestures as OutlineCanvas:
    wheel about the pointer (step 1.15, zoom 0.2–40), pan on middle-drag,
    right-drag and Alt+left-drag.
    """

    clicked = Signal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(320, 320)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.NoFocus)
        self._image = QImage()
        self._margin = 64
        self._cell = 624
        self._dots: tuple[Dot, ...] = ()
        self._done = ""
        self._zoom = 1.0
        self._ox = 0.0
        self._oy = 0.0
        self._custom = False
        self._panning = False
        self._pan_last: QPoint | None = None

    def set_slice(
        self, image: QImage, margin: int, cell: int, dots: tuple[Dot, ...]
    ) -> None:
        self._image = image
        self._margin = margin
        self._cell = cell
        self._dots = dots
        self._done = ""
        self._custom = False
        self._panning = False
        self._pan_last = None
        self.setCursor(Qt.ArrowCursor)
        self._ensure_fit()
        self.update()

    def set_dots(self, dots: tuple[Dot, ...]) -> None:
        self._dots = dots
        self.update()

    def set_done(self, text: str) -> None:
        self._image = QImage()
        self._dots = ()
        self._done = text
        self._custom = False
        self._panning = False
        self._pan_last = None
        self.update()

    def refit(self) -> None:
        self._custom = False
        self._ensure_fit()
        self.update()

    def _ensure_fit(self) -> None:
        if self._custom or self._image.isNull():
            return
        if self.width() < 2 or self.height() < 2:
            return
        self._zoom, self._ox, self._oy = fit_view(
            view_w=float(self.width()),
            view_h=float(self.height()),
            img_w=float(self._image.width()),
            img_h=float(self._image.height()),
        )

    def to_image(self, point: QPointF) -> QPointF:
        self._ensure_fit()
        if self._image.isNull() or self._zoom <= 1e-9:
            return QPointF()
        x = (point.x() - self._ox) / self._zoom
        y = (point.y() - self._oy) / self._zoom
        return QPointF(x, y)

    def _widget_point(self, x: float, y: float) -> QPointF:
        return QPointF(self._ox + x * self._zoom, self._oy + y * self._zoom)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if not self._custom:
            self._ensure_fit()

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        delta = event.angleDelta().y()
        if delta == 0 or self._image.isNull():
            return
        self._ensure_fit()
        factor = _ZOOM_STEP if delta > 0 else 1.0 / _ZOOM_STEP
        pos = event.position()
        self._zoom, self._ox, self._oy = zoom_at_pointer(
            zoom=self._zoom,
            offset_x=self._ox,
            offset_y=self._oy,
            pointer_x=float(pos.x()),
            pointer_y=float(pos.y()),
            factor=factor,
        )
        self._custom = True
        self.update()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        self._ensure_fit()
        pos = event.position().toPoint()
        alt = bool(event.modifiers() & Qt.AltModifier)
        if event.button() in (Qt.MiddleButton, Qt.RightButton) or (
            event.button() == Qt.LeftButton and alt
        ):
            self._panning = True
            self._pan_last = pos
            self._custom = True
            self.setCursor(Qt.ClosedHandCursor)
            return
        if event.button() == Qt.LeftButton and not self._image.isNull():
            pt = self.to_image(event.position())
            inside = (
                0 <= pt.x() < self._image.width() and 0 <= pt.y() < self._image.height()
            )
            if inside:
                self.clicked.emit(pt.x(), pt.y())
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._panning and self._pan_last is not None:
            pos = event.position().toPoint()
            self._ox += pos.x() - self._pan_last.x()
            self._oy += pos.y() - self._pan_last.y()
            self._pan_last = pos
            self.update()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._panning and event.button() in (
            Qt.MiddleButton,
            Qt.RightButton,
            Qt.LeftButton,
        ):
            self._panning = False
            self._pan_last = None
            self.setCursor(Qt.ArrowCursor)
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(20, 20, 20))
        if self._done:
            painter.setPen(QColor("white"))
            painter.drawText(self.rect(), Qt.AlignCenter, self._done)
            return
        self._ensure_fit()
        if self._image.isNull():
            return
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
        target = QRectF(
            self._ox,
            self._oy,
            self._image.width() * self._zoom,
            self._image.height() * self._zoom,
        )
        painter.drawImage(target, self._image)
        self._draw_cell(painter)
        for dot in self._dots:
            self._draw_dot(painter, dot)

    def _draw_cell(self, painter: QPainter) -> None:
        origin = self._widget_point(self._margin, self._margin)
        side = self._cell * self._zoom
        pen = QPen(QColor("white"))
        pen.setWidth(1)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(QRectF(origin.x(), origin.y(), side, side))

    def _draw_dot(self, painter: QPainter, dot: Dot) -> None:
        centre = self._widget_point(dot.x, dot.y)
        color = _CLASS_COLOR.get(dot.cls, QColor("white"))
        painter.setPen(Qt.NoPen)
        painter.setBrush(color)
        painter.drawEllipse(centre, _DOT_RADIUS, _DOT_RADIUS)
        pen = QPen(QColor("black"))
        pen.setWidth(_RING_WIDTH)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawEllipse(centre, _DOT_RADIUS, _DOT_RADIUS)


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
        self.resize(980, 980)
        self.view = _SliceView()
        self.view.clicked.connect(self._on_click)
        self.status_label = QLabel("")
        self.status_label.setFocusPolicy(Qt.NoFocus)
        self._legend = _LegendBar()
        self.legend_tiles: list[_LegendTile] = []
        legend = self.project.legend or {}
        for key, name in KEYS.items():
            tile = _LegendTile(
                key, name, _CLASS_COLOR[name], _thumb_pixmap(self.project_dir, legend.get(name))
            )
            tile.clicked.connect(self._on_legend)
            self._legend._flow.addWidget(tile)
            self.legend_tiles.append(tile)
        layout = QVBoxLayout(self)
        layout.addWidget(self.view, stretch=1)
        layout.addWidget(self._legend)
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
            self._sync_legend()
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
        self._sync_legend()

    def _sync_legend(self) -> None:
        current = self._state.cls if self._state is not None else None
        for tile in self.legend_tiles:
            tile.set_current(tile.class_name == current)

    def _on_click(self, x: float, y: float) -> None:
        if self._state is None:
            return
        self._state.click(x, y)
        self.view.set_dots(self._state.dots)

    def _on_legend(self, key: str) -> None:
        if self._state is None or self._index is None:
            return
        self._state.set_class(key)
        self.status_label.setText(
            _status_text(self._index + 1, len(self.project.slices), self._state.cls)
        )
        self._sync_legend()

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
        if event.key() == Qt.Key_F:
            self.view.refit()
            return
        if self._state is None or self._index is None:
            super().keyPressEvent(event)
            return
        cls = self._class_key(event)
        index = self._index
        if cls is not None:
            self._state.set_class(cls)
            self.status_label.setText(
                _status_text(index + 1, len(self.project.slices), self._state.cls)
            )
            self._sync_legend()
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
