"""Dot review window: the reviewer's own dots on a blind slice.

No outlines, scores, strata, or file names. Rows append to ``review.jsonl``.
Wheel zoom and drag-pan match the outline canvas. The class is chosen from a
reference cell, the same way the review window picks its brush.
"""
from __future__ import annotations

import time
from pathlib import Path

from PIL import Image
from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap, QWheelEvent
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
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
from symsorter.slices.grid import GridSearch

_CLASS_COLOR = {
    "turtle_surface": QColor("#2ca02c"),
    "turtle_deep": QColor("#145a32"),
    "dugong": QColor("#1f77b4"),
    "ray": QColor("#9467bd"),
    "shark": QColor("#4d4d4d"),
    "other_animal": QColor("#ff7f0e"),
    "unsure": QColor("#d4a017"),
    "not_animal": QColor("#7f7f7f"),
    "cant_tell": QColor("#d4a017"),
}
_DOT_RADIUS = 7.0
_RING_WIDTH = 2
_ZOOM_STEP = 1.15  # same step as OutlineCanvas.wheelEvent
_DONE = "All slices done"
_TILE_CONTEXT = 16  # slice px of context around a grid tile
POPUP_THUMB = 96  # reference thumbs in the reference popup
ACTIVE_OUTLINE = "#ffb000"
_KEY_OF = {name: key for key, name in KEYS.items()}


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


def _draw_band(p: QPainter, r: QRect, text: str, bold: bool,
               fill: QColor = QColor(0, 0, 0, 170)) -> None:
    p.fillRect(r, fill)
    f = QFont()
    f.setBold(bold)
    f.setPixelSize(max(10, min(18, r.height() - 6)))
    p.setFont(f)
    p.setPen(QColor(255, 255, 255))
    p.drawText(r.adjusted(4, 0, -4, 0), Qt.AlignCenter,
               p.fontMetrics().elidedText(text, Qt.ElideRight, r.width() - 8))


def _draw_swatch(p: QPainter, r: QRect, label: str, fill: QColor) -> None:
    """The previous class, small (bottom right, above the brush band): its colour and name."""
    p.fillRect(r, fill)
    p.setPen(QPen(QColor(255, 255, 255), 1))
    p.drawRect(r.adjusted(0, 0, -1, -1))
    f = QFont()
    f.setPixelSize(max(8, min(12, r.height() // 3)))
    p.setFont(f)
    p.setPen(QColor(255, 255, 255))
    p.drawText(r.adjusted(2, 0, -2, 0), Qt.AlignCenter | Qt.TextWordWrap,
               label.replace("_", " "))


def _square_pixmap(color: QColor, source: QPixmap | None, side: int) -> QPixmap:
    """A ``side`` square: the thumb letterboxed, or a plain fill of the marker colour."""
    shown = QPixmap(side, side)
    if source is None or source.isNull():
        shown.fill(color)
        return shown
    shown.fill(QColor(32, 32, 32))
    pic = source.scaled(side, side, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    painter = QPainter(shown)
    painter.drawPixmap((side - pic.width()) // 2, (side - pic.height()) // 2, pic)
    painter.end()
    return shown


class _RefCell(QLabel):
    """Top-left of the dot window: the current class thumb, its name and key, the marker
    colour as the brush band, and the previous class as a small swatch. A click opens the
    reference popup."""

    def __init__(self, window: "DotReviewDialog"):
        super().__init__()
        self._window = window
        self.lines: tuple[str, str] = ("", "")  # (class, key) as drawn
        self.previous: str | None = None
        self.setObjectName("refcell")
        self.setAlignment(Qt.AlignCenter)
        self.setFixedSize(200, 200)
        self.setStyleSheet(f"QLabel#refcell {{ border: 3px solid {ACTIVE_OUTLINE}; }}")

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            self._window.open_ref_popup()
        event.accept()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        event.accept()

    def wheelEvent(self, event) -> None:  # noqa: N802
        event.accept()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._window._render_cell()


class _ClassTile(QFrame):
    """One class in the popup: a 96 px thumb, the class name, then the key letter."""

    def __init__(self, key: str, name: str, color: QColor, pixmap: QPixmap | None, on_click):
        super().__init__()
        self.key = key
        self.class_name = name
        self.plain = pixmap is None
        self._on_click = on_click
        self.setObjectName("classTile")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(2)
        self.swatch = QLabel()
        self.swatch.setFixedSize(POPUP_THUMB, POPUP_THUMB)
        self.swatch.setAlignment(Qt.AlignCenter)
        self.swatch.setPixmap(_square_pixmap(color, pixmap, POPUP_THUMB))
        self.name_label = QLabel(name)
        self.name_label.setAlignment(Qt.AlignHCenter)
        self.name_label.setWordWrap(True)
        self.name_label.setFixedWidth(POPUP_THUMB)
        self.letter_label = QLabel(key)
        self.letter_label.setAlignment(Qt.AlignHCenter)
        layout.addWidget(self.swatch)
        layout.addWidget(self.name_label)
        layout.addWidget(self.letter_label)
        for child in (self.swatch, self.name_label, self.letter_label):
            child.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.set_current(False)

    def set_current(self, on: bool) -> None:
        border = ACTIVE_OUTLINE if on else "transparent"
        self.setStyleSheet(
            f"QFrame#classTile {{ border: 3px solid {border}; background: #1c1c1c; }}"
            "QFrame#classTile QLabel { color: #ddd; }"
        )

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            self._on_click()
            return
        super().mousePressEvent(event)


class _RefPopup(QFrame):
    """One thumb per class, in key order. A tile selects that class and closes; Esc or a
    click outside closes.

    ``entries`` and ``on_pick`` let the adjudication window reuse this popup for its
    eight answers. The defaults are the dot reviewer's classes.
    """

    def __init__(self, window, entries=None, on_pick=None):
        super().__init__(window, Qt.Popup)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self._window = window
        self.setObjectName("refpopup")
        self.setStyleSheet(
            "QFrame#refpopup { background: #202020; border: 2px solid #888; } "
            "QLabel { color: #ddd; }"
        )
        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.addWidget(QLabel("click a class · Esc closes"))
        row = QHBoxLayout()
        row.setSpacing(6)
        self.tiles: list[_ClassTile] = []
        items = list(KEYS.items()) if entries is None else list(entries)
        if on_pick is None:
            state = window._state
            current = state.cls if state is not None else None
            choose = window._pick_class
        else:
            current = getattr(window, "_current_answer", None)
            choose = on_pick
        for key, name in items:
            tile = _ClassTile(
                key, name, _CLASS_COLOR.get(name, QColor("#888888")),
                window._thumbs.get(name),
                lambda key=key, choose=choose: choose(key),
            )
            tile.set_current(name == current)
            self.tiles.append(tile)
            row.addWidget(tile)
        outer.addLayout(row)
        self.adjustSize()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key_Escape:
            self.close()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._window._popup is self:
            self._window._popup = None
        super().closeEvent(event)


class _SliceView(QWidget):
    """752 image fitted to the widget, with wheel zoom and drag pan.

    Zoom and pan use the same helpers and the same gestures as OutlineCanvas:
    wheel about the pointer (step 1.15, zoom 0.2–40), pan on middle-drag,
    right-drag, Alt+left-drag and Ctrl+left-drag. ``zoom_on`` centres one
    image point so a span of image pixels fills the shorter side.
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
        self._zoom_request: tuple[float, float, float] | None = None
        self._panning = False
        self._pan_last: QPoint | None = None
        self._show_cell = True
        self._rect: tuple[float, float, float, float] | None = None
        self._grid_tiles: list[tuple] = []
        self._grid_current: int | None = None
        self._grid_seen: set[int] = set()

    def set_slice(
        self, image: QImage, margin: int, cell: int, dots: tuple[Dot, ...]
    ) -> None:
        self._image = image
        self._margin = margin
        self._cell = cell
        self._dots = dots
        self._done = ""
        self._custom = False
        self._zoom_request = None
        self._rect = None
        self._grid_tiles = []
        self._grid_current = None
        self._grid_seen = set()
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
        self._zoom_request = None
        self._rect = None
        self._grid_tiles = []
        self._grid_current = None
        self._grid_seen = set()
        self._panning = False
        self._pan_last = None
        self.update()

    def refit(self) -> None:
        self._custom = False
        self._zoom_request = None
        self._rect = None
        self._ensure_fit()
        self.update()

    def show_rect(self, x0: float, y0: float, x1: float, y1: float) -> None:
        """Fit the image rectangle to the widget and centre it. Zoom is clamped to 0.2–40."""
        self._custom = True
        self._zoom_request = None
        self._rect = (float(x0), float(y0), float(x1), float(y1))
        self._apply_rect()
        self.update()

    def set_grid(self, tiles_px: list[tuple], current: int | None, seen: set[int]) -> None:
        """Tile rectangles in image pixels. Outline ``current``; shade ``seen`` in the whole view."""
        self._grid_tiles = list(tiles_px)
        self._grid_current = current
        self._grid_seen = set(seen)
        self.update()

    def _apply_rect(self) -> None:
        if self._rect is None or self.width() < 2 or self.height() < 2:
            return
        x0, y0, x1, y1 = self._rect
        span_x = max(float(x1 - x0), 1e-9)
        span_y = max(float(y1 - y0), 1e-9)
        zoom = min(float(self.width()) / span_x, float(self.height()) / span_y)
        self._zoom = min(40.0, max(0.2, zoom))
        cx = (x0 + x1) / 2.0
        cy = (y0 + y1) / 2.0
        self._ox = self.width() / 2.0 - cx * self._zoom
        self._oy = self.height() / 2.0 - cy * self._zoom

    def zoom_on(self, x: float, y: float, span_px: float) -> None:
        """Centre image point ``(x, y)``; ``span_px`` fills the shorter side.

        Zoom is ``min(width, height) / span_px``, clamped to 0.2–40. A widget
        smaller than 2 px keeps the request until the next resize or fit.
        """
        self._rect = None
        self._custom = True
        self._zoom_request = (float(x), float(y), float(span_px))
        if self.width() < 2 or self.height() < 2:
            return
        self._apply_zoom_on()
        self.update()

    def _apply_zoom_on(self) -> None:
        if self._zoom_request is None or self.width() < 2 or self.height() < 2:
            return
        x, y, span_px = self._zoom_request
        self._zoom_request = None
        span = span_px if span_px > 1e-9 else 1.0
        zoom = min(float(self.width()), float(self.height())) / span
        self._zoom = min(40.0, max(0.2, zoom))
        self._custom = True
        self._ox = self.width() / 2.0 - x * self._zoom
        self._oy = self.height() / 2.0 - y * self._zoom

    def _ensure_fit(self) -> None:
        if self._rect is not None:
            self._apply_rect()
            return
        if self._zoom_request is not None and self.width() >= 2 and self.height() >= 2:
            self._apply_zoom_on()
            return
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
        if self._rect is not None and self.width() >= 2 and self.height() >= 2:
            self._apply_rect()
            self.update()
            return
        if self._zoom_request is not None and self.width() >= 2 and self.height() >= 2:
            self._apply_zoom_on()
            self.update()
            return
        if not self._custom:
            self._ensure_fit()

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        delta = event.angleDelta().y()
        if delta == 0 or self._image.isNull():
            return
        self._rect = None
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
        ctrl = bool(event.modifiers() & Qt.ControlModifier)
        if event.button() in (Qt.MiddleButton, Qt.RightButton) or (
            event.button() == Qt.LeftButton and (alt or ctrl)
        ):
            self._panning = True
            self._pan_last = pos
            self._custom = True
            self._rect = None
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
        if self._show_cell:
            self._draw_cell(painter)
        for dot in self._dots:
            self._draw_dot(painter, dot)
        self._draw_extra(painter)

    def _draw_extra(self, painter: QPainter) -> None:
        """Tile outline, or a faint shade on seen tiles in the whole-slice view."""
        self._draw_grid(painter)

    def _draw_grid(self, painter: QPainter) -> None:
        if not self._grid_tiles:
            return
        if self._grid_current is None:
            shade = QColor(80, 200, 120, 40)
            for index in self._grid_seen:
                if not 0 <= index < len(self._grid_tiles):
                    continue
                left, top, right, bottom = self._grid_tiles[index]
                rect = QRectF(
                    self._widget_point(left, top), self._widget_point(right, bottom)
                ).normalized()
                painter.fillRect(rect, shade)
            return
        index = self._grid_current
        if not 0 <= index < len(self._grid_tiles):
            return
        left, top, right, bottom = self._grid_tiles[index]
        rect = QRectF(
            self._widget_point(left, top), self._widget_point(right, bottom)
        ).normalized()
        pen = QPen(QColor(255, 215, 0, 230))
        pen.setWidth(2)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(rect)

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
        self._previous: str | None = "turtle_deep"
        self._x_held = False
        self._popup: _RefPopup | None = None
        legend = self.project.legend or {}
        self._thumbs = {
            name: _thumb_pixmap(self.project_dir, legend.get(name)) for name in KEYS.values()
        }

        self.setWindowTitle("Dot review")
        self.resize(980, 980)
        self.view = _SliceView()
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
        self.grid = GridSearch(self.project.slice_px)
        self._baseline: tuple = ()
        self._leave_armed = False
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

    def open_ref_popup(self) -> _RefPopup | None:
        """Click on the reference cell: one thumb per class."""
        if self._state is None:
            return None
        self._close_popup()
        pop = _RefPopup(self)
        self._popup = pop
        at = self.ref_cell.mapToGlobal(QPoint(0, 0))
        pop.move(at.x(), at.y())
        pop.show()
        return pop

    def _close_popup(self) -> None:
        if self._popup is not None:
            self._popup.close()

    def _pick_class(self, key: str) -> None:
        self._close_popup()
        self._select_class(key)

    def _select_class(self, key: str) -> None:
        if self._state is None or self._index is None:
            return
        self._x_held = False
        old = self._state.cls
        self._state.set_class(key)
        if self._state.cls != old:
            self._previous = old
        self.status_label.setText(
            _status_text(self._index + 1, len(self.project.slices), self._state.cls)
        )
        self._render_cell()

    def _swap_class(self) -> None:
        """X: the current and previous class trade places. Nothing, with no previous yet."""
        if self._state is None or self._index is None or self._previous is None:
            return
        key = _KEY_OF.get(self._previous)
        if key is None:
            return
        current = self._state.cls
        self._state.set_class(key)
        self._previous = current
        self.status_label.setText(
            _status_text(self._index + 1, len(self.project.slices), self._state.cls)
        )
        self._render_cell()

    def _render_cell(self) -> None:
        # setFixedSize runs from _RefCell.__init__, before this attribute exists.
        cell = getattr(self, "ref_cell", None)
        if cell is None:
            return
        size = cell.size() - QSize(6, 6)
        side = max(1, min(size.width(), size.height())) if size.width() > 1 else 160
        if self._state is None:
            pm = QPixmap(side, side)
            pm.fill(QColor(32, 32, 32))
            cell.setPixmap(pm)
            cell.lines = ("", "")
            cell.previous = None
            cell.setToolTip("")
            return
        name = self._state.cls
        key = _KEY_OF[name]
        color = _CLASS_COLOR.get(name, QColor("white"))
        pm = _square_pixmap(color, self._thumbs.get(name), side)
        band = max(16, side // 8)
        painter = QPainter(pm)
        _draw_band(painter, QRect(0, 0, side, band), f"{name} · {key}", True)
        _draw_band(
            painter, QRect(0, side - band, side, band), name.replace("_", " "), True, color
        )
        previous = self._previous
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
        # D while X is held opens the next slice on the class from before the hold.
        if self._x_held:
            self._swap_class()
            self._x_held = False
        # The class and the previous class carry over between slices, like the review brush.
        carried = self._state.cls if self._state is not None else None
        self._leave_armed = False
        if index is None:
            self._state = None
            self._index = None
            self._baseline = ()
            self.view.set_done(_DONE)
            self.status_label.setText(_DONE)
            self._render_cell()
            return
        sid = self.project.slices[index]
        self._index = index
        saved = self._rows.get(sid)
        self._state = DotState.from_row(saved) if saved is not None else DotState(sid)
        if carried is not None:
            self._state.cls = carried
        self._baseline = self._state.dots
        self._t0 = time.monotonic()
        image = _load_rgb(self.project_dir / "images" / f"{sid}.jpg")
        self.view.set_slice(
            image, self.project.margin_px, self.project.slice_px, self._state.dots
        )
        self.grid = GridSearch(self.project.slice_px)
        self.grid.current = 0
        if saved is not None:
            self.grid.seen = set(range(len(self.grid.tiles)))
        self._show_tile()
        self.status_label.setText(
            _status_text(index + 1, len(self.project.slices), self._state.cls)
        )
        self._render_cell()

    def _tiles_px(self) -> list[tuple[float, float, float, float]]:
        margin = float(self.project.margin_px)
        return [
            (margin + left, margin + top, margin + right, margin + bottom)
            for left, top, right, bottom in self.grid.tiles
        ]

    def _show_tile(self) -> None:
        if self._state is None:
            return
        grid = self.grid
        grid.mark_seen()
        tiles = self._tiles_px()
        self.view.set_grid(tiles, grid.current, grid.seen)
        if grid.current is None:
            image = self.view._image
            if image.isNull():
                self.view.refit()
            else:
                self.view.show_rect(0, 0, float(image.width()), float(image.height()))
            return
        left, top, right, bottom = tiles[grid.current]
        pad = float(_TILE_CONTEXT)
        self.view.show_rect(left - pad, top - pad, right + pad, bottom + pad)

    def _next_tile(self) -> None:
        if self._state is None:
            return
        self.grid.step(1)
        self._show_tile()

    def _prev_tile(self) -> None:
        if self._state is None:
            return
        self.grid.step(-1)
        self._show_tile()

    def _toggle_whole(self) -> None:
        if self._state is None:
            return
        self.grid.toggle_overview()
        self._show_tile()

    def _refit_view(self) -> None:
        if self._state is None:
            self.view.refit()
            return
        self._show_tile()

    def _dirty(self) -> bool:
        return self._state is not None and self._state.dots != self._baseline

    def _previous_index(self) -> int | None:
        count = len(self.project.slices)
        if count == 0 or self._index == 0:
            return self._index
        if self._index is None:
            return count - 1
        return self._index - 1

    def _next_undone_index(self) -> int | None:
        if self._index is None:
            return None
        for index in range(self._index + 1, len(self.project.slices)):
            if self.project.slices[index] not in self._rows:
                return index
        return None

    def _go(self, index: int | None) -> None:
        if index == self._index:
            return
        if self._dirty() and not self._leave_armed:
            self._leave_armed = True
            self.status_label.setText(
                "unsaved dots \u2014 D to save, \u2190/\u2192 again to leave"
            )
            return
        self._open_at(index)

    def _on_click(self, x: float, y: float) -> None:
        if self._state is None:
            return
        self._leave_armed = False
        self._state.click(x, y)
        self.view.set_dots(self._state.dots)

    def focusNextPrevChild(self, next: bool) -> bool:  # noqa: N802
        """Tab / Shift+Tab step through grid tiles instead of moving keyboard focus."""
        if next:
            self._next_tile()
        else:
            self._prev_tile()
        return True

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
            self._refit_view()
            return
        if event.key() == Qt.Key_G:
            if not event.isAutoRepeat():
                self._toggle_whole()
            return
        if event.key() == Qt.Key_Left:
            if not event.isAutoRepeat():
                self._go(self._previous_index())
            return
        if event.key() == Qt.Key_Right:
            if not event.isAutoRepeat():
                self._go(self._next_undone_index())
            return
        if self._state is None or self._index is None:
            super().keyPressEvent(event)
            return
        if event.key() == Qt.Key_X:
            if event.isAutoRepeat() or (mods & Qt.ShiftModifier):
                return
            if not self._x_held:
                self._swap_class()
                self._x_held = True
            return
        cls = self._class_key(event)
        if cls is not None:
            self._select_class(cls)
            return
        if event.key() == Qt.Key_Z:
            self._leave_armed = False
            self._state.undo()
            self.view.set_dots(self._state.dots)
            return
        if event.key() == Qt.Key_D:
            if event.isAutoRepeat():
                return
            self._save_and_advance()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key_X and not event.isAutoRepeat() and self._x_held:
            self._x_held = False
            self._swap_class()
            return
        super().keyReleaseEvent(event)

    def focusOutEvent(self, event) -> None:  # noqa: N802
        if self._x_held:
            self._x_held = False
            self._swap_class()
        super().focusOutEvent(event)

    def _save_and_advance(self) -> None:
        state, index = self._state, self._index
        if state is None or index is None:
            return
        if self.grid.count_seen != len(self.grid.tiles):
            self.status_label.setText(
                f"tiles seen {self.grid.count_seen}/{len(self.grid.tiles)} "
                "\u2014 Tab to the next"
            )
            return
        seconds = time.monotonic() - self._t0
        row = state.row(
            self.project.set_uuid,
            self.project.review_uuid,
            self.project.reviewer_id,
            seconds,
            tiles_seen=self.grid.count_seen,
        )
        append_row(self._rows_path, row)
        self._rows[row.slice] = row
        nxt = index + 1
        self._open_at(nxt if nxt < len(self.project.slices) else None)
