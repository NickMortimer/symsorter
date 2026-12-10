"""Review session window (v2): one per flight; the grid's top-left cell shows the active
reference and the brush (a click opens the reference popup: every class's references, its
seed and its sort switch), click-to-stamp tiles (one per group) fill the other cells, group
popup. Every tile must be marked before a screen commits (Enter, double-click, or on its own
AUTO_COMMIT_MS after the last tile is marked)."""
from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from PIL import Image
from PySide6.QtCore import (
    QObject, QPoint, QRect, QRunnable, QSize, Qt, QThreadPool, QTimer, Signal,
)
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QDialog, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
    QMessageBox, QRadioButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget,
)

from symsorter.review.brush import REJECT, Brush, brush_name, uncovered
from symsorter.review.crops import ZOOM_LEVELS, context_rect, zoom_rect
from symsorter.review.contract import SORTS
from symsorter.review.flightlock import (
    FlightLocked, Lock, acquire, break_lock, lock_message,
)
from symsorter.review.references import is_reject
from symsorter.review.session import (
    REF_CELLS, ReviewSession, load_review_local, min_grid, save_review_local,
)
from symsorter.review.strip import Slot, StripState
from symsorter.slices.session import LocalSettings

MIN_TILE_NEW = 160
MIN_TILE_RESUME = 120
POPUP_THUMB = 96  # reference thumbs in the reference popup
_CACHE_MAX = 600
# hover zoom: side (px) of the centre square shown while the pointer is over a tile;
# the wheel steps through these (up = closer). Display only, never logged.
HOVER_LEVELS = (192, 160, 128, 112, 96, 80, 64, 48, 32)
HOVER_DEFAULT = 4
BOX_COLOUR = QColor(255, 220, 0)
SELECT_VEIL = QColor(10, 40, 110, 165)
NEIGHBOUR_COLOUR = QColor(0, 230, 255)  # other candidates in the same tile (shown with the box)
AUTO_COMMIT_MS = 1000  # once every tile is marked, the screen commits after this delay
FLASH_MS = 600         # how long Enter on an incomplete screen highlights the unmarked tiles
FLASH_OUTLINE = "#ff3030"
REJECT_OUTLINE = "#dc1e1e"  # frame of a tile marked reject (same red as X_BADGE)


def neighbours_in_crop(c, items) -> list:
    """Other candidates from c's frame whose boxes overlap c's context crop."""
    x1, y1, x2, y2 = context_rect(c.box)
    return [o for o in items if o.frame_stem == c.frame_stem and o.id != c.id
            and o.box[2] > x1 and o.box[0] < x2 and o.box[3] > y1 and o.box[1] < y2]


HELP = ("click stamp with the brush (again: clear) · Shift-click range · X (hold): other animal · "
        "hold C: clicks mark reject (sort stays) · drag: paint "
        "unmarked tiles (C+drag: reject) · A fill unmarked tiles (C+A: reject) · right-click group (click a sighting: ✕ reject it only) · U unsure · Delete clear · every tile must be marked: the "
        "screen then commits by itself, or Enter / double-click · Z undo · Space boxes · "
        "hover/wheel zoom · +/- centre zoom · click the top-left reference cell to pick the "
        "reference to stamp and rank by (a reject thumb hunts rejects), or set a class's sort "
        "(high / low / look)")
X_BADGE = QColor(220, 30, 30)  # a tile whose group has a sighting marked "reject this one only"
ACTIVE_OUTLINE = "#ffb000"
GROUP_BADGE = QColor(255, 176, 0)  # amber chip, bottom left: how many sightings the group has
SHOWN_OUTLINE = "#2d8cff"


def stamp_text(label: str) -> str:
    """The stamp drawn on a tile: the label in capitals, underscores as spaces."""
    return label.replace("_", " ").upper()


def empty_screen_message(label: str) -> str:
    return f"Nothing left for {label} in its score range: click another reference."


def grid_for(width: int, height: int, min_tile: int = MIN_TILE_NEW) -> Tuple[int, int]:
    return max(1, width // min_tile), max(1, height // min_tile)


def fits(grid: Tuple[int, int], width: int, height: int, min_tile: int = MIN_TILE_RESUME) -> bool:
    return width // grid[0] >= min_tile and height // grid[1] >= min_tile


def _load_context(resolve, box) -> Tuple[QImage, str]:
    """Resolve and decode the context crop of a frame (off the UI thread when async).
    Returns (image, status) with status ok / missing / unreadable."""
    try:
        path = resolve()
    except Exception:  # noqa: BLE001
        path = None
    if path is None:
        return QImage(), "missing"
    try:
        with Image.open(path) as im:
            crop = im.crop(context_rect(box)).convert("RGB")
        w, h = crop.size
        return QImage(crop.tobytes(), w, h, w * 3, QImage.Format_RGB888).copy(), "ok"
    except Exception:  # noqa: BLE001
        return QImage(), "unreadable"


class _Signals(QObject):
    loaded = Signal(str, QImage, str)


class _Load(QRunnable):
    def __init__(self, key: str, resolve, box, signals: _Signals) -> None:
        super().__init__()
        self.key, self._resolve, self._box, self._signals = key, resolve, box, signals

    def run(self) -> None:
        img, status = _load_context(self._resolve, self._box)
        try:
            self._signals.loaded.emit(self.key, img, status)
        except RuntimeError:  # window closed while decoding
            pass


def _draw_stamp(pm: QPixmap, text: str) -> None:
    """Blue veil plus the label in large white capitals, centred (wrapped if it must)."""
    p = QPainter(pm)
    p.fillRect(pm.rect(), SELECT_VEIL)
    area = pm.rect().adjusted(4, 4, -4, -4)
    flags = Qt.AlignCenter | Qt.TextWordWrap
    f = QFont()
    f.setBold(True)
    size = max(8, pm.width() // 5)
    while size > 8:
        f.setPixelSize(size)
        p.setFont(f)
        r = p.boundingRect(area, flags, text)
        if r.width() <= area.width() and r.height() <= area.height():
            break
        size -= 1
    f.setPixelSize(size)
    p.setFont(f)
    p.setPen(QColor(255, 255, 255))
    p.drawText(area, flags, text)
    p.end()


def _draw_unsure(pm: QPixmap) -> None:
    p = QPainter(pm)
    f = QFont()
    f.setBold(True)
    f.setPixelSize(max(12, pm.width() // 3))
    p.setFont(f)
    p.setPen(QColor(255, 255, 255))
    p.drawText(pm.rect(), Qt.AlignCenter, "?")
    p.end()


def _draw_x_badge(pm: QPixmap) -> None:
    """Small red square with a white cross, top right."""
    side = max(12, pm.width() // 7)
    r = QRect(pm.width() - side - 3, 3, side, side)
    p = QPainter(pm)
    p.fillRect(r, X_BADGE)
    p.setPen(QPen(QColor(255, 255, 255), max(2, side // 6)))
    k = side // 4
    p.drawLine(r.left() + k, r.top() + k, r.right() - k, r.bottom() - k)
    p.drawLine(r.left() + k, r.bottom() - k, r.right() - k, r.top() + k)
    p.end()


def _draw_group_badge(pm: QPixmap, n: int) -> None:
    """Small amber chip with "×n" in black, bottom left (the ✕ badge is top right)."""
    h = max(16, pm.width() // 7)
    f = QFont()
    f.setBold(True)
    f.setPixelSize(max(11, h - 5))
    p = QPainter(pm)
    p.setFont(f)
    text = f"\u00d7{n}"
    w = p.fontMetrics().horizontalAdvance(text) + 8
    r = QRect(3, pm.height() - h - 3, w, h)
    p.fillRect(r, GROUP_BADGE)
    p.setPen(QColor(0, 0, 0))
    p.drawText(r, Qt.AlignCenter, text)
    p.end()


def _draw_big_x(pm: QPixmap) -> None:
    p = QPainter(pm)
    p.fillRect(pm.rect(), QColor(0, 0, 0, 90))
    p.setPen(QPen(X_BADGE, max(4, pm.width() // 14)))
    k = pm.width() // 5
    p.drawLine(k, k, pm.width() - k, pm.height() - k)
    p.drawLine(k, pm.height() - k, pm.width() - k, k)
    p.end()


def _draw_decided(pm: QPixmap) -> None:
    p = QPainter(pm)
    p.fillRect(pm.rect(), QColor(0, 0, 0, 150))
    p.setPen(QColor(220, 220, 220))
    p.drawText(pm.rect().adjusted(4, 4, -4, -4), Qt.AlignBottom | Qt.AlignHCenter, "decided")
    p.end()


class _Tile(QLabel):
    def __init__(self, index: int, window: "ReviewWindow") -> None:
        super().__init__()
        self.index, self._window = index, window
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setMinimumSize(1, 1)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            self._window._click(self.index, bool(event.modifiers() & Qt.ShiftModifier))
        elif event.button() == Qt.RightButton:
            self._window.explode(self.index)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        """Button down: Qt keeps sending moves to the pressed tile; paint the tile under it."""
        if event.buttons() & Qt.LeftButton:
            i = self._window._tile_at(event.globalPosition().toPoint())
            if i is not None:
                self._window.drag_over(i)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            self._window.end_drag()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            self._window._double_click(self.index)

    def enterEvent(self, event) -> None:  # noqa: N802
        self._window.hover(self.index)

    def leaveEvent(self, event) -> None:  # noqa: N802
        if self._window._hover == self.index:
            self._window.hover(None)

    def wheelEvent(self, event) -> None:  # noqa: N802
        dy = event.angleDelta().y()
        if dy:
            self._window.wheel_zoom(self.index, 1 if dy > 0 else -1)
        event.accept()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._window._render_tile(self.index)


class _GridHost(QWidget):
    """The grid area; a double-click in a gap between tiles commits too."""

    def __init__(self, window: "ReviewWindow") -> None:
        super().__init__()
        self._window = window

    def mousePressEvent(self, event) -> None:  # noqa: N802
        self._window._before_click = None  # a press in a gap changes nothing

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            self._window._double_click(None)


def _brush_fill(label: str) -> QColor:
    return QColor(X_BADGE) if label == REJECT else QColor(SELECT_VEIL.rgb())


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


def _draw_swatch(p: QPainter, r: QRect, label: str) -> None:
    """The previous brush, small (bottom right, above the brush band): its colour and name."""
    p.fillRect(r, _brush_fill(label))
    p.setPen(QPen(QColor(255, 255, 255), 1))
    p.drawRect(r.adjusted(0, 0, -1, -1))
    f = QFont()
    f.setPixelSize(max(8, min(12, r.height() // 3)))
    p.setFont(f)
    p.drawText(r.adjusted(2, 0, -2, 0), Qt.AlignCenter | Qt.TextWordWrap, brush_name(label))


class _RefCell(QLabel):
    """The grid's top-left cell: the active reference (or the seed shown in its place), its
    class and sort on top, the brush (what a click stamps, or "reject") below and the previous
    brush as a small swatch above it. Never a candidate; a click opens the reference popup."""

    def __init__(self, window: "ReviewWindow") -> None:
        super().__init__()
        self._window = window
        self.lines: Tuple[str, str, str] = ("", "", "")  # (class, sort, caption) as drawn
        self.brush: Tuple[Optional[str], Optional[str]] = (None, None)  # (brush, previous) shown
        self.seed: Optional[str] = None
        self.setObjectName("refcell")
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setMinimumSize(1, 1)
        self.setStyleSheet(f"QLabel#refcell {{ border: 3px solid {ACTIVE_OUTLINE}; }}")

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            self._window.open_ref_popup()
        event.accept()  # never reaches the grid (no stamp, no commit)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        event.accept()

    def wheelEvent(self, event) -> None:  # noqa: N802
        event.accept()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._window._render_cell()


class _PopupCell(QLabel):
    def __init__(self, member_id: str, popup: "_GroupPopup") -> None:
        super().__init__()
        self.member_id, self._popup = member_id, popup
        self.setAlignment(Qt.AlignCenter)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            self._popup.toggle_reject(self.member_id)


class _GroupPopup(QFrame):
    """Every sighting of one tile's group in photo order, at tile size. A click marks a
    sighting ✕ (reject this sighting only); Esc or a click outside closes it."""

    def __init__(self, window: "ReviewWindow", tile_index: int, members: list, side: int) -> None:
        super().__init__(window, Qt.Popup)
        self.setAttribute(Qt.WA_DeleteOnClose)  # one popup per right-click: freed when closed
        self._window, self.tile_index, self._side = window, tile_index, side
        self._members = list(members)
        self.setObjectName("grouppopup")
        self.setStyleSheet("QFrame#grouppopup { background: #202020; border: 2px solid #888; }")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        title = QLabel(f"{len(self._members)} sightings of this group, in photo order "
                       "· click a sighting: ✕ reject it only · Esc closes")
        title.setStyleSheet("color: #ddd;")
        outer.addWidget(title)
        host = QWidget()
        grid = QGridLayout(host)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(4)
        area = window.grid_host.size()
        cols = max(1, min(len(self._members), max(1, area.width() - 30) // (side + 4)))
        self._cells: Dict[str, _PopupCell] = {}
        for k, c in enumerate(self._members):
            cell = _PopupCell(c.id, self)
            cell.setFixedSize(side + 6, side + 6)
            self._cells[c.id] = cell
            grid.addWidget(cell, k // cols, k % cols)
        scroll = QScrollArea()
        scroll.setWidget(host)
        scroll.setWidgetResizable(True)
        scroll.setFrameStyle(QFrame.NoFrame)
        scroll.setStyleSheet("background: #202020;")
        outer.addWidget(scroll)
        rows = (len(self._members) + cols - 1) // cols
        want_w = cols * (side + 10) + 30
        want_h = rows * (side + 10) + 50
        self.resize(min(want_w, max(200, area.width())), min(want_h, max(200, area.height())))
        self.refresh()

    def member_ids(self) -> List[str]:
        return [c.id for c in self._members]

    def toggle_reject(self, member_id: str) -> None:
        self._window._toggle_reject(self.tile_index, member_id)

    def refresh(self, key: Optional[str] = None) -> None:
        shown = self._window._screen[self.tile_index].id if self.tile_index < len(
            self._window._screen) else None
        for c in self._members:
            if key is not None and c.id != key:
                continue
            pm = self._window._candidate_pixmap(c, QSize(self._side, self._side),
                                                self._window.session.zoom, self._window._show_box)
            if self._window.session.is_decided(c.id):
                _draw_decided(pm)
            elif c.id in self._window._xs:
                _draw_big_x(pm)
            cell = self._cells[c.id]
            cell.setPixmap(pm)
            cell.setStyleSheet(f"border: 3px solid {SHOWN_OUTLINE if c.id == shown else 'transparent'};")

    def keyPressEvent(self, event) -> None:  # noqa: N802
        k = event.key()
        if k == Qt.Key_Escape:
            self.close()
        elif k in (Qt.Key_Return, Qt.Key_Enter) and not event.isAutoRepeat():
            self.close()
            self._window.commit()
        elif k == Qt.Key_Space:
            if not event.isAutoRepeat():
                self._window._set_box(True)
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self._window._set_box(False)
            return
        super().keyReleaseEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._window._popup is self:
            self._window._popup = None
        super().closeEvent(event)


class _RefThumb(QLabel):
    def __init__(self, on_click) -> None:
        super().__init__()
        self._on_click = on_click
        self.setAlignment(Qt.AlignCenter)
        self.setFixedSize(POPUP_THUMB + 6, POPUP_THUMB + 6)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            self._on_click()


class _RefPopup(QFrame):
    """One row per golden class (turtle first): every reference thumb of the class, the seed
    shown in its place if any, and the class's sort switch. A thumb picks and closes; the
    switch keeps the popup open; Esc or a click outside closes it."""

    def __init__(self, window: "ReviewWindow") -> None:
        super().__init__(window, Qt.Popup)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self._window = window
        self.setObjectName("refpopup")
        self.setStyleSheet("QFrame#refpopup { background: #202020; border: 2px solid #888; } "
                           "QLabel, QRadioButton { color: #ddd; }")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.addWidget(QLabel("click a reference to stamp and rank by it (the seed: its class "
                               "at its reference) · high / low / look: how the class is sorted "
                               "· Esc closes"))
        self._thumbs: Dict[str, _RefThumb] = {}
        self._seed_thumbs: Dict[str, Tuple[_RefThumb, str]] = {}  # class -> (thumb, seed id)
        self._switches: Dict[str, Dict[str, QRadioButton]] = {}
        self._groups: List[QButtonGroup] = []
        self._order: List[str] = []
        for x in window.ref_slots():
            self._order.append(x.cls)
            row = QHBoxLayout()
            name = QLabel(x.cls)
            f = name.font()
            f.setBold(True)
            name.setFont(f)
            name.setMinimumWidth(70)
            row.addWidget(name)
            for rid in window._strip().refs_of(x.cls):
                t = _RefThumb(lambda rid=rid: window.pick_ref(rid))
                ref = window._refs_by_id[rid]
                t.setPixmap(window._ref_pixmap(rid).scaled(
                    POPUP_THUMB, POPUP_THUMB, Qt.KeepAspectRatio, Qt.SmoothTransformation))
                t.setToolTip(f"{x.cls}: {ref.label}")
                self._thumbs[rid] = t
                row.addWidget(t)
            if x.seed is not None:
                t = _RefThumb(lambda c=x.cls: window.pick_seed(c))
                t.setToolTip(f"{x.cls}: {x.caption}")
                self._seed_thumbs[x.cls] = (t, x.seed)
                row.addWidget(t)
            group = QButtonGroup(self)
            self._groups.append(group)
            self._switches[x.cls] = {}
            for sort in SORTS:
                b = QRadioButton(sort)
                group.addButton(b)
                b.clicked.connect(lambda _=False, c=x.cls, srt=sort: window.set_class_sort(c, srt))
                self._switches[x.cls][sort] = b
                row.addWidget(b)
            row.addStretch(1)
            outer.addLayout(row)
        self.refresh()
        self.adjustSize()

    # --- for the window and tests
    def classes(self) -> List[str]:
        return list(self._order)

    def ref_ids(self, cls: str) -> List[str]:
        return [rid for rid in self._thumbs if self._window._refs_by_id[rid].cls == cls]

    def thumb(self, ref_id: str) -> _RefThumb:
        return self._thumbs[ref_id]

    def seed_thumb(self, cls: str) -> _RefThumb:
        return self._seed_thumbs[cls][0]

    def seed_ids(self) -> List[str]:
        return [sid for _, sid in self._seed_thumbs.values()]

    def member_ids(self) -> List[str]:
        return self.seed_ids()

    def switch(self, cls: str, sort: str) -> QRadioButton:
        return self._switches[cls][sort]

    def checked_sort(self, cls: str) -> Optional[str]:
        return next((k for k, b in self._switches[cls].items() if b.isChecked()), None)

    def refresh(self, key: Optional[str] = None) -> None:
        w = self._window
        for x in w.ref_slots():
            for rid in w._strip().refs_of(x.cls):
                on = rid == x.ref_id and x.seed is None
                colour = (ACTIVE_OUTLINE if x.active else "#888") if on else "transparent"
                self._thumbs[rid].setStyleSheet(f"border: 3px solid {colour};")
            got = self._seed_thumbs.get(x.cls)
            if got is not None and (key is None or key == got[1]):
                t, sid = got
                t.setPixmap(w._candidate_pixmap(w.session.candidate(sid),
                                                QSize(POPUP_THUMB, POPUP_THUMB), w.session.zoom))
                colour = ACTIVE_OUTLINE if x.active else "#888"
                t.setStyleSheet(f"border: 3px solid {colour};")
            self._switches[x.cls][x.sort].setChecked(True)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key_Escape:
            self.close()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._window._popup is self:
            self._window._popup = None
        super().closeEvent(event)


class ReviewWindow(QDialog):
    def __init__(self, session: ReviewSession, parent=None, *, load_async: bool = True) -> None:
        super().__init__(parent)
        self._flight_lock = None  # set by open_review_session_dialog; released on close
        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._release_flight_lock)
        self.session, self._load_async = session, load_async
        self.setWindowTitle(f"Review session - {session.candidates.flight}")
        self.resize(1300, 900)
        self._tiles: List[_Tile] = []
        self._screen: list = []
        self._stamps: Dict[str, str] = {}  # shown sighting id -> label, or REJECT
        self._unsure: Set[str] = set()
        self._xs: Set[str] = set()  # sightings marked "reject this sighting only"
        self._group_ids: Dict[str, List[str]] = {}  # shown id -> its group's member ids
        self._marks_gen = 0  # bumped on every change of stamps / unsure / ✕
        self._brush: Optional[Brush] = None  # made from the active reference when first needed
        self._reject_held = False  # C is down: clicks mark reject
        self._x_held = False  # X is down: clicks stamp the other animal
        self._how: Dict[str, str] = {}  # tile id -> how its mark was made (logged as "how")
        self._dragging = False  # the left button is down after a press on a tile
        self._drag: Optional[str] = None  # what the drag paints (None: the press cleared)
        self._auto_timer = QTimer(self)  # armed while every tile is marked
        self._auto_timer.setSingleShot(True)
        self._auto_timer.timeout.connect(self._auto_commit)
        self._cover_message = False  # the message on view is "N tiles not marked"
        self._flash: Set[int] = set()  # unmarked tiles highlighted after a refused commit
        self._flash_timer = QTimer(self)
        self._flash_timer.setSingleShot(True)
        self._flash_timer.timeout.connect(self._end_flash)
        self._before_click: Optional[tuple] = None  # marks before the last click, for double-click
        self._popup = None  # the open _GroupPopup or _RefPopup
        self._missing: Set[str] = set()
        self._unreadable: Set[str] = set()
        self._resolve_lock = threading.Lock()
        self._blocked = False  # resume grid does not fit this display: all keys off
        self._finished = False
        self._resumed: Optional[bool] = None
        self._images: "OrderedDict[str, QImage]" = OrderedDict()
        self._pending: Set[str] = set()
        self._workers: Set[_Load] = set()
        self._signals = _Signals(self)
        self._signals.loaded.connect(self._on_loaded)
        self._grid_cells: Tuple[int, int] = (0, 0)
        self._hover: Optional[int] = None
        self._hover_level = HOVER_DEFAULT
        self._show_box = False
        self._anchor: Optional[int] = None  # last clicked tile, for Shift-click ranges
        self._strip_state: Optional[StripState] = None  # built on the first screen
        self._strip_at_screen = None  # reference state when the screen on view was ranked
        self._strip_undo: list = []   # reference state per committed screen, for Z
        self._ref_pix: Dict[str, QPixmap] = {}  # golden thumbs, loaded once when first needed
        self._refs_by_id = {r.id: r for r in session.refs}
        self._by_frame: Dict[str, list] = {}
        for item in session.candidates.items:
            self._by_frame.setdefault(item.frame_stem, []).append(item)

        layout = QVBoxLayout(self)
        self.header = QLabel("")
        bold = QFont()
        bold.setBold(True)
        self.header.setFont(bold)
        layout.addWidget(self.header)

        self.grid_host = _GridHost(self)
        self.grid_host.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.grid_layout = QGridLayout(self.grid_host)
        self.grid_layout.setContentsMargins(0, 0, 0, 0)
        self.grid_layout.setSpacing(2)
        self.ref_cell = _RefCell(self)
        self.ref_cell.setParent(self.grid_host)
        self.ref_cell.hide()  # shown with the first screen
        layout.addWidget(self.grid_host, 1)

        self.message = QLabel("")
        self.message.setWordWrap(True)
        self.message.setAlignment(Qt.AlignCenter)
        self.message.hide()
        layout.addWidget(self.message)
        help_label = QLabel(HELP)
        help_label.setWordWrap(True)
        layout.addWidget(help_label)

    # ---- geometry -------------------------------------------------------------------
    def grid_area_size(self) -> QSize:
        return self.grid_host.size()

    def _fit_window_to_grid(self, g: Tuple[int, int]) -> None:
        """Grow the window (never beyond the screen) so the saved grid can fit."""
        s = self.grid_area_size()
        need_w, need_h = g[0] * MIN_TILE_NEW, g[1] * MIN_TILE_NEW
        new_w = self.width() + max(0, need_w - s.width())
        new_h = self.height() + max(0, need_h - s.height())
        scr = self.screen()
        if scr is not None:
            avail = scr.availableGeometry()
            new_w, new_h = min(new_w, avail.width()), min(new_h, avail.height())
        if new_w > self.width() or new_h > self.height():
            self.resize(max(new_w, self.width()), max(new_h, self.height()))

    def _check_resume(self) -> bool:
        """A resumed session's saved grid must fit this display (re-checked until it does).
        A new session never locks: its grid is chosen from this display at the first screen."""
        if self._resumed is None:
            self._resumed = self.session.grid is not None
            if self._resumed:
                self._fit_window_to_grid(self.session.grid)
        if not self._resumed:
            return True
        if self.session.done:  # a finished session shows its summary on any display
            return True
        g = self.session.grid
        s = self.grid_area_size()
        if fits(g, s.width(), s.height()):
            self._resumed = False
            self._blocked = False
            return True
        self._blocked = True
        self._show_message(f"This session uses a {g[0]}×{g[1]} grid; this screen is too small "
                           "for it. Use a larger display.")
        return False

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self._blocked:
            self.show_screen()
        elif self._screen and not self._finished and self.session.refresh_provisional():
            self.show_screen()  # no screen decided yet: the grid follows the window

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if self._blocked:
            self.show_screen()

    # ---- screen ---------------------------------------------------------------------
    def show_screen(self, keep_popup: bool = False) -> None:
        """Rank and draw the screen on view. ``keep_popup``: the reference popup stays open
        (a sort switch re-ranked an unmarked screen)."""
        if not keep_popup or not isinstance(self._popup, _RefPopup):
            self._close_popup()
        if not self._check_resume():
            return
        if self.session.done:
            self._finish()
            return
        self._finished = False
        self.message.hide()
        self._screen = self.session.current_screen()
        active = self.session.active_ref()
        self._strip().select(active.id)  # the engine's active reference and sort decide
        self._strip().set_sort(active.cls, self.session.active_sort())
        self._strip_at_screen = self._strip().snapshot()
        self._stamps.clear()
        self._unsure.clear()
        self._xs.clear()
        self._group_ids = {}
        self._how = {}
        self._marks_gen += 1
        self._auto_timer.stop()
        self._flash.clear()
        self._flash_timer.stop()
        self._before_click = None
        self._anchor = None
        cols, rows = self.session.grid or self.session._prov or (1, 1)
        self._build_grid(cols, rows)
        for i, c in enumerate(self._screen):
            self._tiles[i].show()
            self._request(c)
            self._render_tile(i)
        for t in self._tiles[len(self._screen):]:
            t.hide()
            t.clear()
        if not self._screen:
            self._show_message(empty_screen_message(self.session.active_ref().label))
        self._update_header()
        self.ref_cell.show()
        self._render_cell()
        if self._popup is not None:
            self._popup.refresh()

    def _build_grid(self, cols: int, rows: int) -> None:
        """The reference cell at the top left, candidate tiles in the other cells."""
        cols, rows = min_grid((cols, rows))
        if self._grid_cells == (cols, rows):
            return
        for t in self._tiles:
            t.setParent(None)
            t.deleteLater()
        self._tiles = []
        self.grid_layout.removeWidget(self.ref_cell)
        self.grid_layout.addWidget(self.ref_cell, 0, 0)
        for k in range(max(1, cols * rows - REF_CELLS)):
            t = _Tile(k, self)
            self._tiles.append(t)
            cell = k + REF_CELLS
            self.grid_layout.addWidget(t, cell // cols, cell % cols)
        for k in range(cols):
            self.grid_layout.setColumnStretch(k, 1)
        for k in range(rows):
            self.grid_layout.setRowStretch(k, 1)
        self._grid_cells = (cols, rows)

    def _update_header(self) -> None:
        eng = self.session.engine
        self.header.setText(f"{self.session.candidates.flight} · screen {eng.screen_no} · "
                            f"groups left {eng.groups_left} · "
                            f"turtle groups so far {len(self.session.turtle_group_ids())} · "
                            f"stamping {brush_name(self._effective())} · "
                            f"sort {self.session.active_sort()}")

    def _show_message(self, text: str) -> None:
        self.message.setText(text)
        self.message.show()
        self._cover_message = False

    def _finish(self) -> None:
        s = self.session.write_summary()
        for t in self._tiles:
            t.hide()
        self.ref_cell.hide()
        self._screen = []
        self.header.setText(f"{s['flight']} · finished")
        self._show_message(
            f"Finished: {s['screens']} screens, {s['tiles_shown']} tiles shown, "
            f"{s['groups_decided']} groups decided, {s['turtle_groups']} turtle groups, "
            f"{s['unsure_groups']} unsure.")
        self._finished = True

    # ---- marks: stamps, reject, unsure, ✕ -------------------------------------------
    def stamps(self) -> Dict[str, str]:
        """Stamped tiles and their labels (reject marks are not labels)."""
        return {cid: label for cid, label in self._stamps.items() if label != REJECT}

    def rejects(self) -> Set[str]:
        """Tiles marked with the reject brush (logged as unstamped: group rejected)."""
        return {cid for cid, label in self._stamps.items() if label == REJECT}

    def uncovered(self) -> List[int]:
        """Tiles with no stamp, reject mark or unsure mark."""
        return uncovered([c.id for c in self._screen], self._stamps, self._unsure)

    def unsure_ids(self) -> Set[str]:
        return set(self._unsure)

    def single_rejects(self) -> Set[str]:
        return set(self._xs)

    def loading(self) -> bool:
        """True while any tile on this screen is still loading (not found / unreadable
        tiles are resolved and do not count)."""
        return any(c.id in self._pending for c in self._screen)

    def _editable(self, i: int) -> bool:
        return not self._blocked and not self._finished and 0 <= i < len(self._screen)

    def _members_of(self, i: int) -> List[str]:
        cid = self._screen[i].id
        if cid not in self._group_ids:
            self._group_ids[cid] = [m.id for m in self.session.members(cid)]
        return self._group_ids[cid]

    def _changed(self, *tiles: int) -> None:
        self._marks_gen += 1
        for i in tiles:
            self._render_tile(i)
        if self._popup is not None:
            self._popup.refresh()
        self._check_cover()

    def _mark(self, cid: str, label: str, how: str) -> None:
        """Stamp (or reject-mark) one tile with ``label``; it is no longer unsure. A labelled
        shown sighting can't also be rejected on its own; a reject mark keeps its ✕. ``how``
        (contract.HOWS) is logged with the screen."""
        self._unsure.discard(cid)
        self._stamps[cid] = label
        self._how[cid] = how
        if label != REJECT:
            self._xs.discard(cid)

    def stamp(self, i: int) -> None:
        """Click: stamp with the brush; the brush's own label again clears; another label (or
        reject) is replaced. A click on an unsure tile stamps it (never both)."""
        if not self._editable(i):
            return
        cid, label = self._screen[i].id, self._effective()
        if cid not in self._unsure and self._stamps.get(cid) == label:
            del self._stamps[cid]
        else:
            self._mark(cid, label, "click")
        self._anchor = i
        self._changed(i)

    def stamp_range(self, i: int) -> None:
        """Shift-click: stamp every tile from the last clicked one to this one (reading order)."""
        if not self._editable(i):
            return
        if self._anchor is None or self._anchor >= len(self._screen):
            self.stamp(i)
            return
        label = self._effective()
        lo, hi = sorted((self._anchor, i))
        for k in range(lo, hi + 1):
            cid = self._screen[k].id
            if self._stamps.get(cid) != label or cid in self._unsure:  # already so: as it was
                self._mark(cid, label, "range")
        self._changed(*range(lo, hi + 1))

    def fill_uncovered(self) -> None:
        """A: every unmarked tile gets the brush (reject included)."""
        if self._blocked or self._finished:
            return
        todo = self.uncovered()
        label = self._effective()
        for k in todo:
            self._mark(self._screen[k].id, label, "fill")
        self._changed(*todo)

    def drag_over(self, i: int) -> None:
        """The pointer, button down, crossed tile ``i``: an unmarked tile gets what the press
        painted (reject while C was held, else the animal); a marked one is left alone."""
        if not self._dragging or self._drag is None or not self._editable(i):
            return
        cid = self._screen[i].id
        if cid in self._stamps or cid in self._unsure:
            return
        self._mark(cid, self._drag, "drag")
        self._changed(i)

    def end_drag(self) -> None:
        """Button up: the auto-commit's full delay starts now if every tile is marked."""
        if self._dragging:
            self._dragging, self._drag = False, None
            self._check_cover()

    def _tile_at(self, pos: QPoint) -> Optional[int]:
        """The tile under a global screen point, if any (the reference cell is none)."""
        for i, tile in enumerate(self._tiles):
            if tile.isVisible() and tile.rect().contains(tile.mapFromGlobal(pos)):
                return i
        return None

    def toggle_unsure(self, i: int) -> None:
        """U: mark the tile unsure (clears its stamp and ✕); again: clear the mark."""
        if not self._editable(i):
            return
        cid = self._screen[i].id
        if cid in self._unsure:
            self._unsure.discard(cid)
        else:
            self._unsure.add(cid)
            self._stamps.pop(cid, None)
            self._xs.discard(cid)
            self._how[cid] = "key"
        self._changed(i)

    def clear_screen(self) -> None:
        """Delete: every stamp, reject mark, unsure mark and ✕ on the screen."""
        if self._blocked or self._finished:
            return
        self._stamps.clear()
        self._unsure.clear()
        self._xs.clear()
        self._changed(*range(len(self._screen)))

    def _toggle_reject(self, i: int, member_id: str) -> None:
        if not self._editable(i) or member_id not in self._members_of(i):
            return
        if self.session.is_decided(member_id):
            return
        cid = self._screen[i].id
        if member_id in self._xs:
            self._xs.discard(member_id)
        else:
            self._xs.add(member_id)
            if member_id == cid:  # ✕ on the shown sighting: it is no longer stamped or unsure
                if self._stamps.get(cid) != REJECT:  # a reject mark is no label: it stays
                    self._stamps.pop(cid, None)
                self._unsure.discard(cid)
        self._changed(i)

    def _click(self, i: int, shift: bool) -> None:
        before = (dict(self._stamps), set(self._unsure), set(self._xs), self._anchor)
        if shift:
            self.stamp_range(i)
        else:
            self.stamp(i)
        self._before_click = (i, before, self._marks_gen)
        # a drag from here paints what this press put on the tile; a press that cleared it
        # paints nothing
        cid = self._screen[i].id if i < len(self._screen) else None
        self._dragging = True
        self._drag = self._stamps.get(cid) if cid is not None else None

    def _double_click(self, i: Optional[int]) -> None:
        """Commit like Enter, after undoing what the double-click's first click changed."""
        if self._before_click is not None:
            tile, (stamps, unsure, xs, anchor), gen = self._before_click
            if tile == i and gen == self._marks_gen:
                self._stamps, self._unsure, self._xs, self._anchor = stamps, unsure, xs, anchor
                self._changed(*range(len(self._screen)))
            self._before_click = None
        self.commit()

    def explode(self, i: int) -> Optional[_GroupPopup]:
        """Right-click: the tile's whole group in photo order, over the grid."""
        if not self._editable(i):
            return None
        self._close_popup()
        members = self.session.members(self._screen[i].id)
        self._group_ids[self._screen[i].id] = [m.id for m in members]
        for m in members:
            self._request(m)
        tile = self._tiles[i] if i < len(self._tiles) else None
        side = MIN_TILE_NEW
        if tile is not None and tile.width() > 1 and tile.height() > 1:
            side = max(48, min(tile.width(), tile.height()) - 6)
        pop = _GroupPopup(self, i, members, side)
        self._popup = pop
        centre = self.grid_host.mapToGlobal(self.grid_host.rect().center())
        pop.move(centre.x() - pop.width() // 2, centre.y() - pop.height() // 2)
        pop.show()
        return pop

    def _close_popup(self) -> None:
        pop, self._popup = self._popup, None
        if pop is not None:
            pop.close()

    # ---- brush ----------------------------------------------------------------------
    def _brush_label(self, ref_id: str) -> str:
        """What a click stamps while this reference is picked: its label, or REJECT for a
        reference of the reject class."""
        ref = self._refs_by_id[ref_id]
        return REJECT if is_reject(ref) else ref.label

    def _brushes(self) -> Brush:
        """The two animal brushes. On open and resume: the active reference's, or (hunting
        rejects) the first animal class's current reference."""
        if self._brush is None:
            ref = self.session.active_ref()
            if is_reject(ref):
                cls = next(r.cls for r in self.session.refs if not is_reject(r))
                ref = self._refs_by_id[self._strip().current(cls)]
            self._brush = Brush(ref.label, ref.id)
        return self._brush

    def _brush_to_ref(self, ref_id: str) -> None:
        """An animal reference becomes the current brush (held X stamps the previous one;
        release returns here). A reject reference leaves the animal pair alone (clicks mark
        reject while it is active)."""
        if not is_reject(self._refs_by_id[ref_id]):
            self._brushes().pick(self._refs_by_id[ref_id].label, ref_id)

    def _hunting(self) -> bool:
        return is_reject(self.session.active_ref())

    def _effective(self) -> str:
        """What a click stamps now. Held C wins over held X. Held X stamps the alternate
        animal, including while hunting rejects. Otherwise REJECT while hunting, else the
        current animal brush."""
        if self._reject_held:
            return REJECT
        b = self._brushes()
        if self._x_held and b.previous is not None:
            return b.previous
        if self._hunting():
            return REJECT
        return b.current

    def brush(self) -> Tuple[str, Optional[str]]:
        """(what a click stamps, the other swatch). With reject in force the other is the
        animal it goes back to. While X is held the other is the animal release returns to.
        Otherwise the other is the alternate animal a held X stamps."""
        b = self._brushes()
        now = self._effective()
        if now == REJECT or (self._x_held and b.previous is not None):
            other = b.current
        else:
            other = b.previous
        return now, other

    def _brush_changed(self) -> None:
        self._render_cell()
        self._update_header()

    def hold_reject(self, on: bool) -> None:
        """C down / up: clicks (and A) mark reject while it is held. Never re-ranks."""
        if on != self._reject_held:
            self._reject_held = on
            self._brush_changed()

    def hold_swap(self, on: bool) -> None:
        """X down / up: clicks stamp the other animal while it is held. The brush object,
        the active reference and the tile order stay put. A release always lets go, so a
        hold that spans a block or the finish never sticks."""
        if on and (self._blocked or self._finished):
            return
        if on != self._x_held:
            self._x_held = on
            self._brush_changed()

    # ---- references -----------------------------------------------------------------
    def _has_marks(self) -> bool:
        return bool(self._stamps or self._unsure or self._xs)

    def select_ref(self, ref_id: str) -> None:
        """Make a reference active (as a pick in the reference popup would)."""
        if self._blocked or self._finished:
            return
        self._strip().select(ref_id)
        self._brush_to_ref(ref_id)
        self._activate(ref_id)

    def pick_ref(self, ref_id: str) -> None:
        """Popup: a golden thumb was clicked. A change of its class's reference clears that
        class's seed; picking the class's current reference keeps it."""
        self._close_popup()
        self.select_ref(ref_id)

    def pick_seed(self, cls: str) -> None:
        """Popup: a seed thumb was clicked: its class becomes active at its current
        reference, seed kept."""
        self._close_popup()
        self.select_ref(self._strip().current(cls))

    def set_class_sort(self, cls: str, sort: str) -> None:
        """Popup switch: rank every reference of this class by ``sort`` from now on. Like a
        change of reference: an unmarked screen is ranked again at once, otherwise the next
        screen after Enter. The popup stays open."""
        if self._blocked or self._finished:
            return
        self._strip().set_sort(cls, sort)
        if not self._screen or not self._has_marks():
            self.session.set_sort(cls, sort, now=True)
            self.show_screen(keep_popup=True)
            return
        self.session.set_sort(cls, sort)
        self._render_cell()
        self._update_header()

    def _activate(self, ref_id: str) -> None:
        """The active reference sets the stamp label. With no marks on the screen it ranks the
        screen on view again at once; otherwise it ranks the next screen after Enter."""
        if not self._screen or not self._has_marks():
            self.session.set_active(ref_id, now=True)
            self.show_screen()
            return
        self.session.set_active(ref_id)
        self._render_cell()
        self._update_header()

    def open_ref_popup(self) -> Optional[_RefPopup]:
        """Click on the reference cell: every class's references, seed and sort switch."""
        if self._blocked or self._finished:
            return None
        self._close_popup()
        for x in self.ref_slots():
            if x.seed is not None:
                self._request(self.session.candidate(x.seed))
        pop = _RefPopup(self)
        self._popup = pop
        at = self.ref_cell.mapToGlobal(QPoint(0, 0))
        pop.move(at.x(), at.y())
        pop.show()
        return pop

    # ---- commit / undo --------------------------------------------------------------
    def commit(self):
        """Enter: stamped tiles get their labels, reject-marked tiles are rejected. Ignored
        while a tile is loading or when the screen is empty; refused (the unmarked tiles
        flash) while any tile is unmarked. Returns the logged row, or None."""
        if self._blocked or self._finished or not self._screen or self.loading():
            return None
        todo = self.uncovered()
        if todo:
            self._flash_uncovered(todo)
            return None
        self._auto_timer.stop()
        unsure = [c.id for c in self._screen if c.id in self._unsure]
        try:
            how = {c.id: self._how.get(c.id, "click") for c in self._screen
                   if c.id in self._stamps or c.id in self._unsure}
            row = self.session.commit(self.stamps(), unsure, sorted(self._xs), how)
        except (OSError, ValueError) as exc:
            self._show_message(f"This screen was not saved: {exc}")
            return None
        self._strip_undo.append(self._strip_at_screen)
        self._strip().seeded(row.seeds_added)
        self.show_screen()
        return row

    def _check_cover(self) -> None:
        """Every tile marked: (re)arm the auto-commit; otherwise disarm it."""
        if self._screen and not self._blocked and not self._finished and not self.uncovered():
            self._auto_timer.start(AUTO_COMMIT_MS)
            if self._cover_message:
                self.message.hide()
        else:
            self._auto_timer.stop()

    def _auto_commit(self) -> None:
        """The delay ran out with every tile marked. Waits (re-arms) while a tile is loading
        or a popup is open."""
        if self.loading() or self._popup is not None or self._dragging:
            self._auto_timer.start(AUTO_COMMIT_MS)
            return
        self.commit()

    def _flash_uncovered(self, todo: List[int]) -> None:
        self._flash = set(todo)
        self._flash_timer.start(FLASH_MS)
        for i in todo:
            self._render_tile(i)
        self._show_message(f"{len(todo)} tiles not marked")
        self._cover_message = True

    def _end_flash(self) -> None:
        old, self._flash = self._flash, set()
        self._flash_timer.stop()
        for i in old:
            self._render_tile(i)

    def _undo(self) -> None:
        try:
            undone = self.session.undo()
        except OSError as exc:
            self._show_message(f"Undo was not saved: {exc}")
            return
        if undone:
            if self._strip_undo:  # the state as it was when the undone screen was ranked
                self._strip().restore(self._strip_undo.pop())
                self._strip().select(self.session.active_ref().id)
                self._sync_sorts()
            else:  # a screen from before this window opened: derive it from the history
                self._strip_state = None
            # the brush goes back to the undone screen's reference (the old one is previous)
            self._brush_to_ref(self.session.active_ref().id)
            self.show_screen()  # re-reads the reference and sort the undone screen was shown with

    # ---- display zoom and box -------------------------------------------------------
    def tile_zoom(self, i: int) -> Optional[int]:
        """Centre zoom a tile is drawn at: the hover level under the pointer, else the session's."""
        if i == self._hover:
            return HOVER_LEVELS[self._hover_level]
        return self.session.zoom

    def hover(self, i: Optional[int]) -> None:
        old, self._hover = self._hover, i
        for k in {old, i} - {None}:
            self._render_tile(k)

    def wheel_zoom(self, i: int, step: int) -> None:
        self._hover_level = min(len(HOVER_LEVELS) - 1, max(0, self._hover_level + step))
        if self._hover != i:
            self.hover(i)
        else:
            self._render_tile(i)

    def neighbour_boxes(self, c) -> list:
        return neighbours_in_crop(c, self._by_frame.get(c.frame_stem, []))

    def _set_box(self, show: bool) -> None:
        if show != self._show_box:
            self._show_box = show
            for k in range(len(self._screen)):
                self._render_tile(k)
            if self._popup is not None:
                self._popup.refresh()

    def _step_zoom(self, step: int) -> None:
        i = ZOOM_LEVELS.index(self.session.zoom) if self.session.zoom in ZOOM_LEVELS else 0
        j = min(len(ZOOM_LEVELS) - 1, max(0, i + step))
        if j != i:
            self.session.zoom = ZOOM_LEVELS[j]
            for k in range(len(self._screen)):
                self._render_tile(k)
            if self.ref_cell.seed is not None:
                self._render_cell()
            if self._popup is not None:
                self._popup.refresh()

    # ---- images ---------------------------------------------------------------------
    def _resolver_for(self, c):
        def resolve():
            with self._resolve_lock:
                return self.session.frame_path(c)
        return resolve

    def _request(self, c) -> None:
        if c.id in self._images or c.id in self._pending or c.id in self._missing:
            return
        resolve = self._resolver_for(c)
        if not self._load_async:
            img, status = _load_context(resolve, c.box)
            self._on_loaded(c.id, img, status)
            return
        self._pending.add(c.id)
        w = _Load(c.id, resolve, c.box, self._signals)
        w.setAutoDelete(False)
        self._workers.add(w)
        QThreadPool.globalInstance().start(w)

    def _on_loaded(self, key: str, img: QImage, status: str = "ok") -> None:
        self._pending.discard(key)
        self._workers = {w for w in self._workers if w.key != key}
        if status != "ok" or img.isNull():
            self._missing.add(key)
            if status == "unreadable":
                self._unreadable.add(key)
        else:
            self._images[key] = img
            while len(self._images) > _CACHE_MAX:
                self._images.popitem(last=False)
        for i, c in enumerate(self._screen):
            if c.id == key:
                self._render_tile(i)
        if key == self.ref_cell.seed:
            self._render_cell()
        if self._popup is not None and key in self._popup.member_ids():
            self._popup.refresh(key)

    def _candidate_pixmap(self, c, size: QSize, zoom=None, box: bool = False) -> QPixmap:
        side = max(1, min(size.width(), size.height()))
        pm = QPixmap(side, side)
        img = self._images.get(c.id)
        if img is None or c.id in self._missing:
            pm.fill(QColor(110, 110, 110))
            p = QPainter(pm)
            p.setPen(QColor(235, 235, 235))
            text = (("frame unreadable" if c.id in self._unreadable else "frame not found")
                    if c.id in self._missing else "loading…")
            p.drawText(pm.rect(), Qt.AlignCenter | Qt.TextWordWrap, text)
            p.end()
            return pm
        zx1, zy1, zx2, zy2 = zoom_rect(zoom, img.width())
        part = img.copy(QRect(zx1, zy1, zx2 - zx1, zy2 - zy1)).scaled(
            side, side, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        pm = QPixmap.fromImage(part)
        if not box:
            return pm
        cx1, cy1, _, _ = context_rect(c.box)
        k = side / max(1, zx2 - zx1)
        p = QPainter(pm)

        def rect(b):
            return QRect(round((b[0] - cx1 - zx1) * k), round((b[1] - cy1 - zy1) * k),
                         round((b[2] - b[0]) * k), round((b[3] - b[1]) * k))
        p.setPen(QPen(NEIGHBOUR_COLOUR, 1, Qt.DashLine))
        for o in self.neighbour_boxes(c):
            p.drawRect(rect(o.box))
        p.setPen(QPen(BOX_COLOUR, 1))
        p.drawRect(rect(c.box))
        p.end()
        return pm

    def _render_tile(self, i: int) -> None:
        if i >= len(self._tiles) or i >= len(self._screen):
            return
        tile, c = self._tiles[i], self._screen[i]
        size = tile.size() - QSize(6, 6)
        pm = self._candidate_pixmap(c, size if size.width() > 1 else QSize(MIN_TILE_NEW, MIN_TILE_NEW),
                                    self.tile_zoom(i), self._show_box)
        label = self._stamps.get(c.id)
        if label is not None and i != self._hover:  # under the pointer the tile shows plain
            if label == REJECT:
                _draw_big_x(pm)
            else:
                _draw_stamp(pm, stamp_text(label))
        if c.id in self._unsure:
            _draw_unsure(pm)
        if self._xs and any(m in self._xs for m in self._members_of(i)):
            _draw_x_badge(pm)
        members = len(self._members_of(i))
        if members > 1:  # stays under the pointer, unlike the stamp text
            _draw_group_badge(pm, members)
        tile.setPixmap(pm)
        if i in self._flash:
            border, width = FLASH_OUTLINE, 5
        elif label is not None:
            border, width = (REJECT_OUTLINE if label == REJECT else SHOWN_OUTLINE), 5
        else:
            border, width = ("#e0a000" if c.id in self._unsure else "transparent"), 3
        tile.setStyleSheet(f"border: {width}px solid {border};")

    # ---- reference state and cell -----------------------------------------------------
    def _strip(self) -> StripState:
        if self._strip_state is None:
            eng = self.session.engine
            self._strip_state = StripState.from_history(
                self.session.refs, eng.history if eng is not None else [],
                self.session.active_ref().id, self.session.active_sort())
            self._sync_sorts()
        return self._strip_state

    def _sync_sorts(self) -> None:
        """The session ranks every class by the sort the reference state shows."""
        for cls, sort in self._strip().sorts().items():
            if self.session.sort_of(cls) != sort:
                self.session.set_sort(cls, sort)

    def ref_slots(self) -> List[Slot]:
        """Every golden class (turtle first): current reference, seed, caption, sort."""
        return self._strip().slots()

    def _ref_pixmap(self, ref_id: str) -> QPixmap:
        pm = self._ref_pix.get(ref_id)
        if pm is None:
            pm = QPixmap(str(self._refs_by_id[ref_id].thumb))
            self._ref_pix[ref_id] = pm
        return pm

    def _render_cell(self) -> None:
        if self.ref_cell.isHidden():  # no screen yet, or finished
            return
        x = self._strip().cell()
        size = self.ref_cell.size() - QSize(6, 6)
        side = max(1, min(size.width(), size.height())) if size.width() > 1 else MIN_TILE_NEW
        if x.seed is not None:
            c = self.session.candidate(x.seed)
            self._request(c)
            pm = self._candidate_pixmap(c, QSize(side, side), self.session.zoom)
        else:
            pm = QPixmap(side, side)
            pm.fill(QColor(32, 32, 32))
            src = self._ref_pixmap(x.ref_id)
            if not src.isNull():
                pic = src.scaled(side, side, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                p = QPainter(pm)
                p.drawPixmap((side - pic.width()) // 2, (side - pic.height()) // 2, pic)
                p.end()
        now, other = self.brush()
        # the brush below: the reference's caption while it stamps the active label
        caption = x.caption if now == self._brush_label(x.ref_id) else brush_name(now)
        band = max(16, side // 8)
        p = QPainter(pm)
        _draw_band(p, QRect(0, 0, side, band), f"{x.cls} · {x.sort}", True)
        _draw_band(p, QRect(0, side - band, side, band), caption, True, _brush_fill(now))
        if other is not None:
            sw = max(24, side // 3)
            _draw_swatch(p, QRect(side - sw - 3, side - band - sw // 2 - 3, sw, sw // 2),
                         other)
        p.end()
        self.ref_cell.setPixmap(pm)
        self.ref_cell.lines = (x.cls, x.sort, caption)
        self.ref_cell.brush = (brush_name(now), brush_name(other))
        self.ref_cell.seed = x.seed
        prev = f" (X: {brush_name(other)})" if other is not None and now != REJECT else ""
        self.ref_cell.setToolTip(f"{x.cls} · sort {x.sort} · stamps {caption}{prev}"
                                 " · click: pick a reference or change the sort")

    # ---- keys -----------------------------------------------------------------------
    def keyPressEvent(self, event) -> None:  # noqa: N802
        k, mods = event.key(), event.modifiers()
        if k == Qt.Key_Space:
            if not event.isAutoRepeat():
                self._set_box(True)
            return
        if k == Qt.Key_Escape:  # closes the group popup only, never the review window
            return
        if k == Qt.Key_C:  # held: clicks mark reject (any modifier, so Shift-click ranges)
            if not event.isAutoRepeat():
                self.hold_reject(True)
            return
        if k == Qt.Key_X and not mods & (
                Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier | Qt.ShiftModifier):
            if not event.isAutoRepeat():
                self.hold_swap(True)
            return
        plain = not mods & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier)
        if k in (Qt.Key_Plus, Qt.Key_Equal) and (plain or mods & Qt.ControlModifier):
            self._step_zoom(+1)
            return
        if k in (Qt.Key_Minus, Qt.Key_Underscore) and (plain or mods & Qt.ControlModifier):
            self._step_zoom(-1)
            return
        if plain and not mods & Qt.ShiftModifier and not event.isAutoRepeat():
            if k == Qt.Key_Z:
                if not self._blocked:
                    self._undo()
                return
            if k in (Qt.Key_Return, Qt.Key_Enter):
                self.commit()  # never while a tile is loading or the screen is empty
                return
            if k == Qt.Key_U:
                if self._hover is not None:
                    self.toggle_unsure(self._hover)
                return
            if k in (Qt.Key_Delete, Qt.Key_Backspace):  # Backspace is the Mac "delete" key
                self.clear_screen()
                return
            if k == Qt.Key_A:
                self.fill_uncovered()
                return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self._set_box(False)
            return
        if event.key() == Qt.Key_C and not event.isAutoRepeat():
            self.hold_reject(False)
            return
        if event.key() == Qt.Key_X and not event.isAutoRepeat():
            self.hold_swap(False)
            return
        super().keyReleaseEvent(event)

    def focusOutEvent(self, event) -> None:  # noqa: N802
        """A C, an X or a button released in another window never arrives: let them go here."""
        self.hold_reject(False)
        self.hold_swap(False)
        self.end_drag()
        super().focusOutEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802
        super().closeEvent(event)
        if event.isAccepted():
            self._release_flight_lock()

    def _release_flight_lock(self) -> None:
        """Drop this window's flight lock. Safe to call more than once."""
        lock = self._flight_lock
        self._flight_lock = None
        if lock is not None:
            lock.release()


_OPEN: dict = {}
_NOTICES: list = []  # open non-modal error boxes (kept alive until closed)


def _ask_break_lock(parent, info: dict) -> bool:
    """True when the user chooses Break lock. Tests replace this."""
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Warning)
    box.setWindowTitle("Flight locked")
    box.setText(lock_message(info))
    break_btn = box.addButton("Break lock", QMessageBox.AcceptRole)
    cancel = box.addButton("Cancel", QMessageBox.RejectRole)
    box.setDefaultButton(cancel)
    box.exec()
    return box.clickedButton() is break_btn


def _take_flight_lock(parent, flight_dir: Path, holder: str) -> Optional[Lock]:
    """The review lock, or None if the user leaves an existing lock in place."""
    while True:
        try:
            return acquire(flight_dir, holder, "review")
        except FlightLocked as exc:
            if not _ask_break_lock(parent, exc.info):
                return None
            break_lock(flight_dir)


def _notice(parent, title: str, text: str) -> QMessageBox:
    """A warning that does not block: shown with open(), so nothing waits for a click."""
    box = QMessageBox(QMessageBox.Warning, title, text, QMessageBox.Ok, parent)
    _NOTICES.append(box)
    box.finished.connect(lambda *_: _NOTICES.remove(box) if box in _NOTICES else None)
    box.open()
    return box


def _settings_for(parent, root: Path) -> Optional[Tuple[LocalSettings, bool]]:
    """Stored review.local.json, validated; asks (prefilled) when absent or no longer usable.
    Returns (settings, needs_save) or None if the user cancelled."""
    from symsorter.slices.session import validate_local
    from symsorter.ui.slice_review import _ask_settings

    local = load_review_local(root)
    if local is not None:
        try:
            return validate_local(local.survey_roots, local.reviewer), False
        except ValueError:
            roots, reviewer = list(local.survey_roots), local.reviewer
    else:
        from symsorter.ui.frame_settings import load_frame_settings
        roots, reviewer = load_frame_settings().survey_roots, None
    got = _ask_settings(parent, roots, reviewer)
    if got is None:
        return None
    return LocalSettings(got[0], got[1]), True


def open_review_session_dialog(parent, flight_dir: Optional[Path] = None) -> Optional[ReviewWindow]:
    """One window per flight, over every golden class in <flight>/../golden/."""
    if flight_dir is None:
        chosen = QFileDialog.getExistingDirectory(parent, "Open review flight folder")
        if not chosen:
            return None
        flight_dir = Path(chosen)
    flight_dir = Path(flight_dir)
    key = str(flight_dir.resolve())
    existing = _OPEN.get(key)
    if existing is not None and existing.isVisible():
        existing.raise_()
        existing.activateWindow()
        return existing
    lock = None
    win = None
    try:
        root = flight_dir.parent
        got_local = _settings_for(parent, root)
        if got_local is None:
            return None
        local, save = got_local
        lock = _take_flight_lock(parent, flight_dir, local.reviewer)
        if lock is None:
            return None
        holder: dict = {}
        session = ReviewSession(flight_dir, root / "golden", local,
                                tiles_for=lambda: grid_for(
                                    holder["w"].grid_area_size().width(),
                                    holder["w"].grid_area_size().height()) if "w" in holder
                                else (1, 1))
        win = ReviewWindow(session, parent)
        win._flight_lock = lock
        lock = None  # closeEvent and aboutToQuit release it
        holder["w"] = win
        if save:
            save_review_local(root, local)
        win.show()  # shown first so the grid area has its real size
    except Exception as exc:  # noqa: BLE001
        if lock is not None:
            lock.release()
        if win is not None:
            win.close()
        _notice(parent, "Cannot open review session", str(exc))
        return None
    _OPEN[key] = win
    win.show_screen()
    return win
