"""Review session window: a fixed grid of candidate tiles, golden strip, T/R/U/Z keys."""
from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from PIL import Image
from PySide6.QtCore import QObject, QRect, QRunnable, QSize, Qt, QThreadPool, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QGridLayout, QHBoxLayout, QInputDialog, QLabel, QMessageBox, QScrollArea,
    QSizePolicy, QVBoxLayout, QWidget,
)

from symsorter.review.contract import load_decisions
from symsorter.review.crops import ZOOM_LEVELS, context_rect, zoom_rect
from symsorter.review.session import ReviewSession, load_review_local, save_review_local
from symsorter.slices.session import LocalSettings

MIN_TILE_NEW = 160
MIN_TILE_RESUME = 120
STRIP_THUMB = 72
_CACHE_MAX = 600
# hover zoom: side (px) of the centre square shown while the pointer is over a tile;
# the wheel steps through these (up = closer). Display only, never logged.
HOVER_LEVELS = (192, 160, 128, 112, 96, 80, 64, 48, 32)
HOVER_DEFAULT = 4
BOX_COLOUR = QColor(255, 220, 0)
SELECT_VEIL = QColor(10, 40, 110, 165)
NEIGHBOUR_COLOUR = QColor(0, 230, 255)  # other candidates in the same tile (shown with the box)


def neighbours_in_crop(c, items) -> list:
    """Other candidates from c's frame whose boxes overlap c's context crop."""
    x1, y1, x2, y2 = context_rect(c.box)
    return [o for o in items if o.frame_stem == c.frame_stem and o.id != c.id
            and o.box[2] > x1 and o.box[0] < x2 and o.box[3] > y1 and o.box[1] < y2]

HELP = ("Click toggle select (Shift-click range) · hover zooms, wheel sets how far · "
        "hold Space show box · T selected are {cls} (none selected: all) · "
        "R selected are rejects (none selected: all rejected) · U mark selected unsure · "
        "Z undo last screen · +/- centre zoom")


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


class _Tile(QLabel):
    def __init__(self, index: int, window: "ReviewWindow") -> None:
        super().__init__()
        self.index, self._window = index, window
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setMinimumSize(1, 1)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            if event.modifiers() & Qt.ShiftModifier:
                self._window.select_range(self.index)
            else:  # plain, Ctrl or Cmd click: toggle this tile, keep the rest
                self._window.toggle(self.index)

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


class ReviewWindow(QDialog):
    def __init__(self, session: ReviewSession, parent=None, *, load_async: bool = True) -> None:
        super().__init__(parent)
        self.session, self._load_async = session, load_async
        self.setWindowTitle(f"Review session - {session.candidates.flight} - {session.cls}")
        self.resize(1300, 900)
        self._tiles: List[_Tile] = []
        self._screen: list = []
        self._selected: Set[str] = set()
        self._unsure: Set[str] = set()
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
        self._by_frame: Dict[str, list] = {}
        for item in session.candidates.items:
            self._by_frame.setdefault(item.frame_stem, []).append(item)

        layout = QVBoxLayout(self)
        self.header = QLabel("")
        bold = QFont()
        bold.setBold(True)
        self.header.setFont(bold)
        layout.addWidget(self.header)

        self.strip_host = QWidget()
        self.strip_layout = QHBoxLayout(self.strip_host)
        self.strip_layout.setContentsMargins(0, 0, 0, 0)
        self.strip_layout.setAlignment(Qt.AlignLeft)
        self.strip = QScrollArea()
        self.strip.setWidget(self.strip_host)
        self.strip.setWidgetResizable(True)
        self.strip.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.strip.setFixedHeight(STRIP_THUMB + 28)
        layout.addWidget(self.strip)

        self.grid_host = QWidget()
        self.grid_host.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.grid_layout = QGridLayout(self.grid_host)
        self.grid_layout.setContentsMargins(0, 0, 0, 0)
        self.grid_layout.setSpacing(2)
        layout.addWidget(self.grid_host, 1)

        self.message = QLabel("")
        self.message.setWordWrap(True)
        self.message.setAlignment(Qt.AlignCenter)
        self.message.hide()
        layout.addWidget(self.message)
        help_label = QLabel(HELP.format(cls=session.cls))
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
        self._show_message(f"This session uses a {g[0]}\u00d7{g[1]} grid; this screen is too small "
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
    def show_screen(self) -> None:
        if not self._check_resume():
            return
        if self.session.done:
            self._finish()
            return
        self._finished = False
        self.message.hide()
        self._screen = self.session.current_screen()
        self._selected.clear()
        self._anchor = None
        self._unsure.clear()
        cols, rows = self.session.grid or self.session._prov or (1, 1)
        self._build_grid(cols, rows)
        for i, c in enumerate(self._screen):
            self._tiles[i].show()
            self._request(c)
            self._render_tile(i)
        for t in self._tiles[len(self._screen):]:
            t.hide()
            t.clear()
        self._update_header()
        self._fill_strip()

    def _build_grid(self, cols: int, rows: int) -> None:
        if self._grid_cells == (cols, rows):
            return
        for t in self._tiles:
            t.setParent(None)
            t.deleteLater()
        self._tiles = []
        for k in range(cols * rows):
            t = _Tile(k, self)
            self._tiles.append(t)
            self.grid_layout.addWidget(t, k // cols, k % cols)
        for k in range(cols):
            self.grid_layout.setColumnStretch(k, 1)
        for k in range(rows):
            self.grid_layout.setRowStretch(k, 1)
        self._grid_cells = (cols, rows)

    def _update_header(self) -> None:
        eng = self.session.engine
        found = sum(len(h.positive) for h in eng.history)
        self.header.setText(f"{self.session.candidates.flight} · {self.session.cls} · "
                            f"screen {eng.screen_no} · pool left {eng.remaining} · "
                            f"found {found}")

    def _show_message(self, text: str) -> None:
        self.message.setText(text)
        self.message.show()

    def _finish(self) -> None:
        s = self.session.write_summary()
        for t in self._tiles:
            t.hide()
        self.header.setText(f"{s['flight']} · {s['class']} · finished")
        self._show_message(
            f"Finished: {s['screens']} screens, {s['tiles_shown']} tiles shown, "
            f"{s['positives']} {s['class']}, {s['unsure']} unsure, {s['rejects']} rejects.")
        self._finished = True

    # ---- selection ------------------------------------------------------------------
    def selected_ids(self) -> Set[str]:
        return set(self._selected)

    def unsure_ids(self) -> Set[str]:
        return set(self._unsure)

    def loading(self) -> bool:
        """True while any tile on this screen is still loading (not found / unreadable
        tiles are resolved and do not count)."""
        return any(c.id in self._pending for c in self._screen)

    def toggle(self, tile_index: int) -> None:
        if self._blocked or self._finished or not 0 <= tile_index < len(self._screen):
            return
        cid = self._screen[tile_index].id
        if cid in self._unsure:  # clicking an unsure tile clears the mark; never both
            self._unsure.discard(cid)
        elif cid in self._selected:
            self._selected.discard(cid)
        else:
            self._selected.add(cid)
        self._anchor = tile_index
        self._render_tile(tile_index)

    def select_range(self, tile_index: int) -> None:
        """Shift-click: select every tile from the last clicked one to this one (reading order)."""
        if self._blocked or self._finished or not 0 <= tile_index < len(self._screen):
            return
        if self._anchor is None or self._anchor >= len(self._screen):
            self.toggle(tile_index)
            return
        lo, hi = sorted((self._anchor, tile_index))
        for i in range(lo, hi + 1):
            cid = self._screen[i].id
            self._unsure.discard(cid)
            self._selected.add(cid)
            self._render_tile(i)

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

    def _mark_unsure(self) -> None:
        if not self._selected:
            return
        self._unsure |= self._selected
        self._selected.clear()
        for i in range(len(self._screen)):
            self._render_tile(i)

    def _end(self, key: str) -> None:
        self.session.end_screen(key, self._selected - self._unsure, self._unsure)
        self.show_screen()

    def _undo(self) -> None:
        if self.session.undo():
            self.show_screen()

    def _step_zoom(self, step: int) -> None:
        i = ZOOM_LEVELS.index(self.session.zoom) if self.session.zoom in ZOOM_LEVELS else 0
        j = min(len(ZOOM_LEVELS) - 1, max(0, i + step))
        if j != i:
            self.session.zoom = ZOOM_LEVELS[j]
            for k in range(len(self._screen)):
                self._render_tile(k)
            self._fill_strip()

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
        self._fill_strip_thumb(key)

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
        if c.id in self._selected and i != self._hover:
            # selected: dark blue veil and a tick; hovering shows the tile plain again
            p = QPainter(pm)
            p.fillRect(pm.rect(), SELECT_VEIL)
            f = QFont()
            f.setBold(True)
            f.setPixelSize(max(14, pm.width() // 4))
            p.setFont(f)
            p.setPen(QColor(255, 255, 255))
            p.drawText(pm.rect().adjusted(6, 2, 0, 0), Qt.AlignLeft | Qt.AlignTop, "\u2713")
            p.end()
        if c.id in self._unsure:
            p = QPainter(pm)
            f = QFont()
            f.setBold(True)
            f.setPixelSize(max(12, pm.width() // 3))
            p.setFont(f)
            p.setPen(QColor(255, 255, 255))
            p.drawText(pm.rect(), Qt.AlignCenter, "?")
            p.end()
        tile.setPixmap(pm)
        border = "#2d8cff" if c.id in self._selected else ("#e0a000" if c.id in self._unsure
                                                          else "transparent")
        tile.setStyleSheet(f"border: {5 if c.id in self._selected else 3}px solid {border};")

    # ---- strip ----------------------------------------------------------------------
    def _fill_strip(self) -> None:
        while self.strip_layout.count():
            w = self.strip_layout.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        self._strip_seeds: Dict[str, QLabel] = {}
        for path in self.session.golden.thumbs:
            self.strip_layout.addWidget(self._thumb_label(QPixmap(str(path))))
        sep = QLabel("|")
        sep.setAlignment(Qt.AlignCenter)
        self.strip_layout.addWidget(sep)
        for c in self.session.seed_candidates():
            lab = self._thumb_label(QPixmap())
            self._strip_seeds[c.id] = lab
            self._request(c)
            self._fill_strip_thumb(c.id)
            self.strip_layout.addWidget(lab)

    def _thumb_label(self, pm: QPixmap) -> QLabel:
        lab = QLabel()
        lab.setFixedSize(STRIP_THUMB, STRIP_THUMB)
        lab.setAlignment(Qt.AlignCenter)
        if not pm.isNull():
            lab.setPixmap(pm.scaled(STRIP_THUMB, STRIP_THUMB, Qt.KeepAspectRatio,
                                    Qt.SmoothTransformation))
        return lab

    def _fill_strip_thumb(self, key: str) -> None:
        lab = getattr(self, "_strip_seeds", {}).get(key)
        if lab is None:
            return
        for c in self.session.seed_candidates():
            if c.id == key:
                lab.setPixmap(self._candidate_pixmap(c, QSize(STRIP_THUMB, STRIP_THUMB),
                                                     self.session.zoom))

    # ---- keys -----------------------------------------------------------------------
    def keyPressEvent(self, event) -> None:  # noqa: N802
        k, mods = event.key(), event.modifiers()
        if k == Qt.Key_Space:
            if not event.isAutoRepeat():
                self._set_box(True)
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
            if self._blocked or self._finished:
                return
            if k in (Qt.Key_T, Qt.Key_R):
                if not self.loading():  # never decide a screen before every tile is seen
                    self._end("T" if k == Qt.Key_T else "R")
                return
            if k == Qt.Key_U:
                self._mark_unsure()
                return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self._set_box(False)
            return
        super().keyReleaseEvent(event)


_OPEN: dict = {}


def _newest_golden(root: Path) -> Path:
    versions = [p for p in root.glob("v*") if p.is_dir() and p.name[1:].isdigit()]
    if not versions:
        raise FileNotFoundError(f"No golden library (v<N>) under {root}")
    return max(versions, key=lambda p: int(p.name[1:]))


def golden_classes(root: Path) -> List[str]:
    """Classes with at least one golden version under <root>/golden/<class>/v<N>."""
    base = Path(root) / "golden"
    if not base.is_dir():
        return []
    return sorted(d.name for d in base.iterdir()
                  if d.is_dir() and any(p.is_dir() and p.name[1:].isdigit() for p in d.glob("v*")))


def _golden_for(flight_dir: Path, cls: str) -> Path:
    """The golden version a flight's decisions log started on; the newest for a new flight."""
    root = Path(flight_dir).parent / "golden" / cls
    rows = load_decisions(Path(flight_dir) / cls / "decisions.jsonl")
    if not rows:
        return _newest_golden(root)
    version = rows[0].golden_version
    path = root / version
    if not path.is_dir():
        raise FileNotFoundError(f"This flight was started with golden library {version}, "
                                f"but {path} is missing. Restore it to continue.")
    return path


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


def open_review_session_dialog(parent, flight_dir: Optional[Path] = None, cls: Optional[str] = None,
                               golden_dir: Optional[Path] = None) -> Optional[ReviewWindow]:
    if flight_dir is None:
        chosen = QFileDialog.getExistingDirectory(parent, "Open review flight folder")
        if not chosen:
            return None
        flight_dir = Path(chosen)
    flight_dir = Path(flight_dir)
    if cls is None:
        classes = golden_classes(flight_dir.parent) or ["turtle"]
        if len(classes) == 1:
            cls = classes[0]
        else:
            cls, ok = QInputDialog.getItem(parent, "Review session", "Class to review:", classes,
                                           classes.index("turtle") if "turtle" in classes else 0, False)
            if not ok or not cls:
                return None
    key = f"{flight_dir.resolve()}::{cls}"  # one window per flight and class
    existing = _OPEN.get(key)
    if existing is not None and existing.isVisible():
        existing.raise_()
        existing.activateWindow()
        return existing
    try:
        root = flight_dir.parent
        got_local = _settings_for(parent, root)
        if got_local is None:
            return None
        local, save = got_local
        if golden_dir is None:
            golden_dir = _golden_for(flight_dir, cls)
        holder: dict = {}
        session = ReviewSession(flight_dir, cls, golden_dir, local,
                                tiles_for=lambda: grid_for(
                                    holder["w"].grid_area_size().width(),
                                    holder["w"].grid_area_size().height()) if "w" in holder
                                else (1, 1))
        win = ReviewWindow(session, parent)
        holder["w"] = win
        if save:
            save_review_local(root, local)
        win.show()  # shown first so the grid area has its real size
    except Exception as exc:  # noqa: BLE001
        QMessageBox.warning(parent, "Cannot open review session", str(exc))
        return None
    _OPEN[key] = win
    win.show_screen()
    return win
