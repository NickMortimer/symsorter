"""Review session window: a fixed grid of candidate tiles, golden strip, T/R/U/Z keys."""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from PIL import Image
from PySide6.QtCore import QObject, QRect, QRunnable, QSize, Qt, QThreadPool, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QMessageBox, QScrollArea,
    QSizePolicy, QVBoxLayout, QWidget,
)

from symsorter.review.crops import ZOOM_LEVELS, context_rect, zoom_rect
from symsorter.review.session import ReviewSession, load_review_local, save_review_local
from symsorter.slices.session import LocalSettings

MIN_TILE_NEW = 160
MIN_TILE_RESUME = 120
STRIP_THUMB = 72
_CACHE_MAX = 600

HELP = ("Click toggle select · T selected are turtles (none selected: all) · "
        "R selected are rejects (none selected: all rejected) · U mark selected unsure · "
        "Z undo last screen · +/- centre zoom")


def grid_for(width: int, height: int, min_tile: int = MIN_TILE_NEW) -> Tuple[int, int]:
    return max(1, width // min_tile), max(1, height // min_tile)


def fits(grid: Tuple[int, int], width: int, height: int, min_tile: int = MIN_TILE_RESUME) -> bool:
    return width // grid[0] >= min_tile and height // grid[1] >= min_tile


def _load_context(path: str, box) -> QImage:
    """Context crop of a frame (decoded off the UI thread); null image on failure."""
    try:
        with Image.open(path) as im:
            crop = im.convert("RGB").crop(context_rect(box))
        w, h = crop.size
        return QImage(crop.tobytes(), w, h, w * 3, QImage.Format_RGB888).copy()
    except Exception:  # noqa: BLE001
        return QImage()


class _Signals(QObject):
    loaded = Signal(str, QImage)


class _Load(QRunnable):
    def __init__(self, key: str, path: str, box, signals: _Signals) -> None:
        super().__init__()
        self.key, self._path, self._box, self._signals = key, path, box, signals

    def run(self) -> None:
        img = _load_context(self._path, self._box)
        try:
            self._signals.loaded.emit(self.key, img)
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
            self._window.toggle(self.index)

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
        self._blocked = False  # resume grid does not fit this display: all keys off
        self._finished = False
        self._checked = False
        self._images: "OrderedDict[str, QImage]" = OrderedDict()
        self._pending: Set[str] = set()
        self._workers: Set[_Load] = set()
        self._signals = _Signals(self)
        self._signals.loaded.connect(self._on_loaded)
        self._grid_cells: Tuple[int, int] = (0, 0)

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
        help_label = QLabel(HELP)
        help_label.setWordWrap(True)
        layout.addWidget(help_label)

    # ---- geometry -------------------------------------------------------------------
    def grid_area_size(self) -> QSize:
        return self.grid_host.size()

    def _check_resume(self) -> bool:
        """On resume the saved grid must still fit this display."""
        g = self.session.grid
        if self._checked or g is None:
            return not self._blocked
        self._checked = True
        s = self.grid_area_size()
        if fits(g, s.width(), s.height()):
            return True
        self._blocked = True
        self._show_message(f"This session uses a {g[0]}×{g[1]} grid; this screen is too small "
                           "for it. Use a larger display.")
        return False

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
        turtles = sum(len(h.positive) for h in eng.history)
        self.header.setText(f"{self.session.candidates.flight} · {self.session.cls} · "
                            f"screen {eng.screen_no} · pool left {eng.remaining} · "
                            f"turtles {turtles}")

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
            f"{s['positives']} turtles, {s['unsure']} unsure, {s['rejects']} rejects.")
        self._finished = True

    # ---- selection ------------------------------------------------------------------
    def selected_ids(self) -> Set[str]:
        return set(self._selected)

    def unsure_ids(self) -> Set[str]:
        return set(self._unsure)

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
        self._render_tile(tile_index)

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
    def _request(self, c) -> None:
        if c.id in self._images or c.id in self._pending or c.id in self._missing:
            return
        path = self.session.frame_path(c)
        if path is None:
            self._missing.add(c.id)
            return
        if not self._load_async:
            img = _load_context(str(path), c.box)
            self._on_loaded(c.id, img)
            return
        self._pending.add(c.id)
        w = _Load(c.id, str(path), c.box, self._signals)
        w.setAutoDelete(False)
        self._workers.add(w)
        QThreadPool.globalInstance().start(w)

    def _on_loaded(self, key: str, img: QImage) -> None:
        self._pending.discard(key)
        self._workers = {w for w in self._workers if w.key != key}
        if img.isNull():
            self._missing.add(key)
        else:
            self._images[key] = img
            while len(self._images) > _CACHE_MAX:
                self._images.popitem(last=False)
        for i, c in enumerate(self._screen):
            if c.id == key:
                self._render_tile(i)
        self._fill_strip_thumb(key)

    def _candidate_pixmap(self, c, size: QSize) -> QPixmap:
        side = max(1, min(size.width(), size.height()))
        pm = QPixmap(side, side)
        img = self._images.get(c.id)
        if img is None or c.id in self._missing:
            pm.fill(QColor(110, 110, 110))
            p = QPainter(pm)
            p.setPen(QColor(235, 235, 235))
            text = "frame not found" if c.id in self._missing else "loading…"
            p.drawText(pm.rect(), Qt.AlignCenter | Qt.TextWordWrap, text)
            p.end()
            return pm
        zx1, zy1, zx2, zy2 = zoom_rect(self.session.zoom, img.width())
        part = img.copy(QRect(zx1, zy1, zx2 - zx1, zy2 - zy1)).scaled(
            side, side, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        pm = QPixmap.fromImage(part)
        cx1, cy1, _, _ = context_rect(c.box)
        k = side / max(1, zx2 - zx1)
        p = QPainter(pm)
        p.setPen(QPen(QColor(255, 220, 0), 1))
        p.drawRect(QRect(round((c.box[0] - cx1 - zx1) * k), round((c.box[1] - cy1 - zy1) * k),
                         round((c.box[2] - c.box[0]) * k), round((c.box[3] - c.box[1]) * k)))
        p.end()
        return pm

    def _render_tile(self, i: int) -> None:
        if i >= len(self._tiles) or i >= len(self._screen):
            return
        tile, c = self._tiles[i], self._screen[i]
        size = tile.size() - QSize(6, 6)
        pm = self._candidate_pixmap(c, size if size.width() > 1 else QSize(MIN_TILE_NEW, MIN_TILE_NEW))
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
        tile.setStyleSheet(f"border: 3px solid {border};")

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
                lab.setPixmap(self._candidate_pixmap(c, QSize(STRIP_THUMB, STRIP_THUMB)))

    # ---- keys -----------------------------------------------------------------------
    def keyPressEvent(self, event) -> None:  # noqa: N802
        k, mods = event.key(), event.modifiers()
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
            if k == Qt.Key_T:
                self._end("T")
                return
            if k == Qt.Key_R:
                self._end("R")
                return
            if k == Qt.Key_U:
                self._mark_unsure()
                return
        super().keyPressEvent(event)


_OPEN: dict = {}


def _newest_golden(root: Path) -> Path:
    versions = [p for p in root.glob("v*") if p.is_dir() and p.name[1:].isdigit()]
    if not versions:
        raise FileNotFoundError(f"No golden library (v<N>) under {root}")
    return max(versions, key=lambda p: int(p.name[1:]))


def open_review_session_dialog(parent, flight_dir: Optional[Path] = None, cls: str = "turtle",
                               golden_dir: Optional[Path] = None) -> Optional[ReviewWindow]:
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
    try:
        root = flight_dir.parent
        local = load_review_local(root)
        fresh = local is None
        if fresh:
            from symsorter.ui.frame_settings import load_frame_settings
            from symsorter.ui.slice_review import _ask_settings
            got = _ask_settings(parent, load_frame_settings().survey_roots)
            if got is None:
                return None
            local = LocalSettings(got[0], got[1])
        if golden_dir is None:
            golden_dir = _newest_golden(root / "golden" / cls)
        holder: dict = {}
        session = ReviewSession(flight_dir, cls, golden_dir, local,
                                tiles_for=lambda: grid_for(
                                    holder["w"].grid_area_size().width(),
                                    holder["w"].grid_area_size().height()) if "w" in holder
                                else (1, 1))
        win = ReviewWindow(session, parent)
        holder["w"] = win
        if fresh:
            save_review_local(root, local)
        win.show()  # shown first so the grid area has its real size
    except Exception as exc:  # noqa: BLE001
        QMessageBox.warning(parent, "Cannot open review session", str(exc))
        return None
    _OPEN[key] = win
    win.show_screen()
    return win
