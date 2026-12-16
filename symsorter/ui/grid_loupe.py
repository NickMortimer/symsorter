"""Hold Option/Alt and scroll over a grid tile for a closer look inside its thumbnail.

Display only: nothing here touches labels, stamps, selection or logs. The loupe reads the
thumbnail file itself (not the resized grid icon), so it shows every pixel the file has.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from typing import Any

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, Qt
from PySide6.QtGui import QGuiApplication, QImage, QPainter
from PySide6.QtWidgets import QApplication, QLabel

ZOOM_MIN = 1.0  # whole thumbnail fills the loupe
ZOOM_MAX = 6.0
ZOOM_DEFAULT = 2.0
ZOOM_STEP = 1.25
LOUPE_SIZE = 720  # the outline canvas size (outline_dialog.DEFAULT_DISPLAY_SIZE)
SCREEN_FRACTION = 0.9
GAP = 12
CACHE_SIZE = 32


def loupe_source_rect(img_w: int, img_h: int, u: float, v: float, zoom: float):
    """Square region (x, y, w, h) of the image to show.

    ``u``/``v`` are the pointer position inside the tile, 0..1 (clamped). At zoom 1 the whole
    short side is shown; the region is kept inside the image.
    """
    zoom = max(ZOOM_MIN, min(ZOOM_MAX, float(zoom)))
    u = max(0.0, min(1.0, float(u)))
    v = max(0.0, min(1.0, float(v)))
    side = min(img_w, img_h) / zoom
    x = min(max(u * img_w - side / 2, 0.0), img_w - side)
    y = min(max(v * img_h - side / 2, 0.0), img_h - side)
    return (float(x), float(y), float(side), float(side))


def place_loupe(tile: QRect, size: int, avail: QRect) -> QPoint:
    """Top-left of a ``size`` square loupe beside ``tile``, never covering it, kept on screen."""
    size = int(size)
    room = {
        "right": avail.right() - tile.right() - GAP,
        "left": tile.left() - avail.left() - GAP,
        "below": avail.bottom() - tile.bottom() - GAP,
        "above": tile.top() - avail.top() - GAP,
    }
    side = max(room, key=room.get)

    def clamp(val, lo, hi):
        return max(lo, min(val, hi))

    if side in ("right", "left"):
        x = tile.right() + GAP + 1 if side == "right" else tile.left() - GAP - size
        y = clamp(tile.center().y() - size // 2, avail.top(), avail.bottom() - size + 1)
    else:
        y = tile.bottom() + GAP + 1 if side == "below" else tile.top() - GAP - size
        x = clamp(tile.center().x() - size // 2, avail.left(), avail.right() - size + 1)
    x = clamp(x, avail.left(), avail.right() - size + 1)
    y = clamp(y, avail.top(), avail.bottom() - size + 1)
    return QPoint(int(x), int(y))


class _LoupeWidget(QLabel):
    def __init__(self) -> None:
        super().__init__(None, Qt.ToolTip | Qt.FramelessWindowHint | Qt.WindowTransparentForInput)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setStyleSheet("border: 2px solid #ffd400; background: #000;")
        self.setAlignment(Qt.AlignCenter)


class GridLoupe(QObject):
    """Event filter on the grid viewport: Alt+wheel opens the loupe, the pointer pans it."""

    def __init__(self, browser: Any):
        super().__init__(browser if isinstance(browser, QObject) else None)
        self.browser = browser
        self.zoom = ZOOM_DEFAULT
        self._widget: _LoupeWidget | None = None
        self._index = None
        self._cache: OrderedDict[str, QImage] = OrderedDict()

    # -- wiring ---------------------------------------------------------
    def ensure_installed(self) -> None:
        view = getattr(self.browser, "view", None)
        if view is None:
            return
        view.viewport().installEventFilter(self)
        view.installEventFilter(self)  # key release of Alt

    def is_open(self) -> bool:
        return self._widget is not None and self._widget.isVisible()

    # -- image ----------------------------------------------------------
    def _load(self, fn: str) -> QImage | None:
        if fn in self._cache:
            self._cache.move_to_end(fn)
            return self._cache[fn]
        folder = getattr(self.browser, "folder", "") or ""
        for path in (os.path.join(folder, fn), os.path.join(folder, os.path.basename(fn)), fn):
            if os.path.isfile(path):
                img = QImage(path)
                if not img.isNull():
                    self._cache[fn] = img
                    while len(self._cache) > CACHE_SIZE:
                        self._cache.popitem(last=False)
                    return img
        return None

    # -- show / hide ----------------------------------------------------
    def close(self) -> None:
        if self._widget is not None:
            self._widget.hide()
        self._index = None

    def _show_at(self, viewport_pos: QPoint) -> bool:
        view = self.browser.view
        index = view.indexAt(viewport_pos)
        if not index.isValid():
            self.close()
            return False
        fn = index.data(Qt.UserRole)
        img = self._load(fn) if fn else None
        if img is None:
            self.close()
            return False
        cell = view.visualRect(index)
        icon = int(getattr(self.browser, "icon_size", 128)) or 128
        side = min(icon, cell.width(), cell.height()) or icon
        tile = QRect(cell.center().x() - side // 2, cell.top(), side, side)
        u = (viewport_pos.x() - tile.left()) / max(tile.width(), 1)
        v = (viewport_pos.y() - tile.top()) / max(tile.height(), 1)
        x, y, w, h = loupe_source_rect(img.width(), img.height(), u, v, self.zoom)

        screen = QGuiApplication.screenAt(view.viewport().mapToGlobal(viewport_pos)) or QGuiApplication.primaryScreen()
        avail = screen.availableGeometry()
        size = int(min(LOUPE_SIZE, avail.height() * SCREEN_FRACTION, avail.width() * SCREEN_FRACTION))
        crop = img.copy(QRect(int(round(x)), int(round(y)), max(int(round(w)), 1), max(int(round(h)), 1)))
        scaled = crop.scaled(size, size, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)

        if self._widget is None:
            self._widget = _LoupeWidget()
        self._widget.setFixedSize(size, size)
        from PySide6.QtGui import QPixmap

        self._widget.setPixmap(QPixmap.fromImage(scaled))
        tile_global = QRect(view.viewport().mapToGlobal(tile.topLeft()), tile.size())
        self._widget.move(place_loupe(tile_global, size, avail))
        self._widget.show()
        self._index = index
        return True

    # -- events ---------------------------------------------------------
    def eventFilter(self, obj, event):  # noqa: N802
        view = getattr(self.browser, "view", None)
        if view is None:
            return False
        t = event.type()
        if t == QEvent.Wheel and obj is view.viewport():
            if not (event.modifiers() & Qt.AltModifier):
                return False
            delta = event.angleDelta().y() or event.angleDelta().x()  # some platforms swap axes under Alt
            if delta:
                factor = ZOOM_STEP if delta > 0 else 1 / ZOOM_STEP
                self.zoom = max(ZOOM_MIN, min(ZOOM_MAX, self.zoom * factor))
            self._show_at(event.position().toPoint())
            event.accept()
            return True
        if t == QEvent.MouseMove and obj is view.viewport() and self.is_open():
            if QApplication.keyboardModifiers() & Qt.AltModifier:
                self._show_at(event.position().toPoint())
            else:
                self.close()
            return False  # never swallow moves: painting and selection still work
        if t == QEvent.Leave and obj is view.viewport():
            self.close()
            return False
        if t == QEvent.KeyRelease and event.key() == Qt.Key_Alt:
            self.close()
            return False
        if t == QEvent.WindowDeactivate:
            self.close()
        return False
