"""Slice review window: a thin Qt shell over ``symsorter.slices.session.ReviewSession``."""
from __future__ import annotations

import getpass
import json
import math
import tempfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, List, Optional

from PIL import Image
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtGui import QFont, QImage, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup, QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout, QInputDialog,
    QCheckBox, QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
    QRadioButton, QVBoxLayout,
)

from symsorter.outline.backends import load_sam_model, sam_polygon
from symsorter.slices.grid import GridSearch
from symsorter.slices.geometry import sam_window, to_frame, to_view, view_rect
from symsorter.slices.session import (
    LocalSettings, ReviewSession, SaveRefused, load_local, save_local, validate_local,
)
from symsorter.ui.outline_dialog import OutlineCanvas

_CACHE_SIZE = 4
# Keys follow the Outline viewer wherever the action exists there (tools, N = save & next,
# Left/Right = prev/next, Delete); slice-only actions use keys the viewer leaves free.
_KEYS = {Qt.Key_C: "_complete", Qt.Key_N: "_complete", Qt.Key_X: "_reject",
         Qt.Key_Right: "_next", Qt.Key_Left: "_prev", Qt.Key_G: "_toggle_overview",
         Qt.Key_Delete: "delete_selected", Qt.Key_Backspace: "delete_selected"}
_SHIFT_KEYS = {Qt.Key_R: "_recentre", Qt.Key_A: "_adopt", Qt.Key_Space: "_skip"}
_SAVE_KEYS = (Qt.Key_C, Qt.Key_N, Qt.Key_X, Qt.Key_Space)
_TOOL_KEYS = {Qt.Key_E: "edit", Qt.Key_A: "add_point", Qt.Key_L: "lasso", Qt.Key_R: "eraser",
              Qt.Key_P: "point", Qt.Key_B: "box", Qt.Key_D: "delete", Qt.Key_H: "view"}
_TOOLS = [("Edit", "edit"), ("Add point", "add_point"), ("Lasso (-pts)", "lasso"),
          ("Eraser", "eraser"), ("SAM +", "point"), ("SAM box +", "box"), ("Del poly", "delete"),
          ("Pan", "view")]
HELP = ("Tab / Shift+Tab next / previous tile (last tile is red; Tab on it completes if Auto is "
        "ticked) · G whole slice · C or N complete (after every tile) · "
        "hold Space hide outlines · X reject · Shift+Space skip · → next · ← prev · Shift+R re-centre · Shift+A adopt neighbours · "
        "tools as Outline viewer: E edit · A add point · L lasso · R eraser · P SAM point · "
        "B SAM box · D delete · H pan · F fit")


def _load_crop(path: str, rect: tuple) -> QImage:
    """Decode the view rect of a frame with Pillow (runs off the UI thread)."""
    try:
        with Image.open(path) as im:
            crop = im.convert("RGB").crop(rect)
        w, h = crop.size
        return QImage(crop.tobytes(), w, h, w * 3, QImage.Format_RGB888).copy()
    except Exception:  # noqa: BLE001
        return QImage()


class _Signals(QObject):
    loaded = Signal(str, QImage)


class _Load(QRunnable):
    def __init__(self, key: str, path: str, rect: tuple, signals: _Signals) -> None:
        super().__init__()
        self.key, self._path, self._rect, self._signals = key, path, rect, signals

    def run(self) -> None:
        img = _load_crop(self._path, self._rect)
        try:
            self._signals.loaded.emit(self.key, img)
        except RuntimeError:  # dialog closed while this worker was still decoding
            pass


class SliceReviewDialog(QDialog):
    def __init__(self, session: ReviewSession, parent=None, *, load_async: bool = True,
                 sam_model: str = "sam_b.pt", device: Optional[str] = None,
                 grid_required: bool = True) -> None:
        super().__init__(parent)
        self.grid_required = grid_required
        self._grid: Optional[GridSearch] = None
        self._grid_key: Optional[tuple] = None
        self.session, self._load_async = session, load_async
        self.sam_model_name, self.device, self._sam = sam_model, device, None
        self._polys: list[dict[str, Any]] = []
        self._view: tuple = (0, 0, 1, 1)
        self._want: Optional[str] = None
        self._shown_key: Optional[str] = None  # key of the image actually on the canvas
        self._images: OrderedDict[str, QImage] = OrderedDict()
        self._pending: set[str] = set()
        self._workers: set[_Load] = set()
        self._signals = _Signals(self)
        self._signals.loaded.connect(self._on_loaded)
        self.resize(900, 940)

        layout = QVBoxLayout(self)
        self.title_label = QLabel("")
        bold = QFont()
        bold.setBold(True)
        self.title_label.setFont(bold)
        layout.addWidget(self.title_label)
        row = QHBoxLayout()
        row.addWidget(QLabel("Tool:"))
        self.mode_group = QButtonGroup(self)
        self.radios: dict[str, QRadioButton] = {}
        for text, mode in _TOOLS:
            r = QRadioButton(text)
            r.setFocusPolicy(Qt.NoFocus)  # keep Space/letters for the dialog
            r.toggled.connect(lambda on, m=mode: on and self.canvas.set_mode(m))
            self.mode_group.addButton(r)
            self.radios[mode] = r
            row.addWidget(r)
        row.addStretch()
        self.auto_box = QCheckBox("Auto-complete on Tab after last tile")
        self.auto_box.setFocusPolicy(Qt.NoFocus)
        self.auto_box.setToolTip("Tab on the red (last) tile saves the slice as complete and opens "
                                 "the next one. Off: Tab returns to the whole slice.")
        row.addWidget(self.auto_box)
        layout.addLayout(row)
        self.canvas = OutlineCanvas()
        self.canvas.setMinimumSize(640, 640)
        self.canvas.polygonsChanged.connect(self._on_canvas_changed)
        self.canvas.pointSeeded.connect(self._on_point_seed)
        self.canvas.boxSeeded.connect(self._on_box_seed)
        self.canvas.statusMessage.connect(self._set_status)
        layout.addWidget(self.canvas, stretch=1)
        self.progress_bar = QProgressBar()
        self.progress_bar.setFormat("%v / %m reviewed")
        layout.addWidget(self.progress_bar)
        self.status_label = QLabel(HELP)
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        nav = QHBoxLayout()
        for text, slot in (("Complete (C)", "_complete"), ("Reject (X)", "_reject"),
                           ("Skip (⇧Space)", "_skip"), ("Prev (←)", "_prev"),
                           ("◀ Tile", "_prev_tile"), ("Tile ▶ (Tab)", "_next_tile"),
                           ("Next (→)", "_next"), ("Re-centre (⇧R)", "_recentre"),
                           ("Adopt (⇧A)", "_adopt"), ("Settings…", "_edit_settings")):
            b = QPushButton(text)
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(getattr(self, slot))
            nav.addWidget(b)
        layout.addLayout(nav)
        self.radios["edit"].setChecked(True)
        self.canvas.setFocus()

    # -- small helpers ----------------------------------------------------
    def _set_status(self, text: str) -> None:
        self.status_label.setText(text)

    def _ask_reason(self) -> Optional[str]:
        text, ok = QInputDialog.getText(self, "Reject slice", "Reason (optional):")
        if not ok:
            return None
        return text.strip()

    def _make_leave_box(self) -> tuple:
        box = QMessageBox(QMessageBox.Question, "Unsaved edits",
                          "This slice has unsaved edits.", parent=self)
        save = box.addButton("Save as complete", QMessageBox.AcceptRole)
        discard = box.addButton("Discard", QMessageBox.DestructiveRole)
        cancel = box.addButton("Cancel", QMessageBox.RejectRole)
        box.setDefaultButton(cancel)  # Space/Enter must never save by accident
        box.setEscapeButton(cancel)
        cancel.setFocus()
        return box, save, discard

    def _ask_leave(self) -> str:
        box, save, discard = self._make_leave_box()
        box.exec()
        return {save: "save", discard: "discard"}.get(box.clickedButton(), "cancel")

    def _leave_ok(self) -> bool:
        if not self.session.dirty:
            return True
        choice = self._ask_leave()
        if choice == "discard":
            self.session.discard_changes()
            return True
        if choice == "save":
            if self._save_blocked() or self._grid_blocked():
                return False
            try:
                self.session.save("complete")
            except SaveRefused as e:
                if e.moved:
                    self.show_current(refit=False)
                self._set_status(str(e))
                return False
            return True
        return False

    # -- display ----------------------------------------------------------
    def show_current(self, refit: bool = True) -> None:
        s, cur = self.session, self.session.current
        lk = s.lookup()
        self._shown_key = None
        x0, y0 = s.position()
        self._view = view_rect(x0, y0, cur.size, s.project.margin_px, cur.frame_wh)
        key_grid = (cur.slice_id, x0, y0, cur.size)
        if key_grid != self._grid_key:  # new slice or re-centred: the tiles moved, start again
            self._grid, self._grid_key = GridSearch(cur.size), key_grid
        self._update_title()
        self._polys = [{"label": "turtle", "points": p, "flags": {}, "shape_type": "polygon"}
                       for p in (to_view(q, self._view) for q in s.polygons())]
        if lk.problem or lk.path is None:
            self._want = None
            self._push(QPixmap(), 1, 1, False)
            self.canvas.set_message(f"{lk.problem or 'frame missing'}: {cur.frame_stem}")
            self.canvas.set_crop_rect(None)
            self.canvas.set_overlays([])
            self.canvas.set_grid([], None, set())
            return
        v = self._view
        self.canvas.set_crop_rect((x0 - v[0], y0 - v[1], x0 - v[0] + cur.size, y0 - v[1] + cur.size))
        self.canvas.set_overlays([to_view(p, v) for p in s.neighbours()])
        key = self._key(cur.slice_id, v)
        self._want = key
        img = self._images.get(key)
        if img is None and not self._load_async:
            img = _load_crop(str(lk.path), v)
            if not img.isNull():
                self._remember(key, img)
        if img is not None and not img.isNull():
            self._push(QPixmap.fromImage(img), v[2] - v[0], v[3] - v[1], refit)
            self._shown_key = key
        else:
            self._push(QPixmap(), v[2] - v[0], v[3] - v[1], False)
            self.canvas.set_message("Loading…" if self._load_async else "frame unreadable")
            if self._load_async:
                self._start(key, str(lk.path), v)
        self._apply_grid(zoom=refit)
        if self._load_async:
            self._prefetch()

    def _push(self, pix: QPixmap, w: int, h: int, refit: bool) -> None:
        self.canvas.set_message(None)
        self.canvas.set_scene(pix, self._polys, selected_index=None,
                              image_width=w, image_height=h, refit=refit)

    @staticmethod
    def _key(slice_id: str, rect: tuple) -> str:
        return f"{slice_id}|{rect}"

    def _remember(self, key: str, img: QImage) -> None:
        self._images.pop(key, None)
        self._images[key] = img
        while len(self._images) > _CACHE_SIZE:
            self._images.popitem(last=False)

    def _start(self, key: str, path: str, rect: tuple) -> None:
        if key in self._pending:
            return
        self._pending.add(key)
        w = _Load(key, path, rect, self._signals)
        self._workers.add(w)
        QThreadPool.globalInstance().start(w)

    def _prefetch(self) -> None:
        s = self.session
        for i in range(s.index + 1, len(s.project.slices)):
            lk = s.lookup(i)
            if s.status(i) is None and lk.problem is None and lk.path is not None:
                sp = s.project.slices[i]
                rect = view_rect(sp.x0, sp.y0, sp.size, s.project.margin_px, sp.frame_wh)
                key = self._key(sp.slice_id, rect)
                if key not in self._images:
                    self._start(key, str(lk.path), rect)
                return

    def _on_loaded(self, key: str, img: QImage) -> None:
        self._pending.discard(key)
        self._workers = {w for w in self._workers if w.key != key}
        if not img.isNull():
            self._remember(key, img)
        if key != self._want:
            return
        if img.isNull():
            self.canvas.set_message("frame unreadable")
            return
        v = self._view
        self._push(QPixmap.fromImage(img), v[2] - v[0], v[3] - v[1], True)
        self._shown_key = key
        self._apply_grid(zoom=True)

    # -- grid search ----------------------------------------------------
    def _image_shown(self) -> bool:
        return self._shown_key is not None and self._shown_key == self._want

    def _apply_grid(self, zoom: bool) -> None:
        """Draw the tiles, mark the current one seen if the image is up, and zoom to it."""
        g = self._grid
        if g is None:
            return
        x0, y0 = self.session.position()
        cx, cy = x0 - self._view[0], y0 - self._view[1]
        tiles = [(cx + l, cy + t, cx + r, cy + b) for l, t, r, b in g.tiles]
        if self._image_shown():
            g.mark_seen()
        self.canvas.set_grid(tiles, g.current, g.seen)
        if zoom and self._image_shown():
            size = self.session.current.size
            rect = tiles[g.current] if g.current is not None else (cx, cy, cx + size, cy + size)
            self.canvas.zoom_to_rect(*rect)
        self._update_title()

    def _tile_step(self, d: int) -> None:
        if self._grid is None or not self._image_shown():
            return
        g = self._grid
        if d > 0 and g.current == len(g.tiles) - 1 and self.auto_box.isChecked():
            self._complete()  # still gated: refused with a message if a tile was skipped
            return
        self._grid.step(d)
        self._apply_grid(zoom=True)

    def _next_tile(self) -> None:
        self._tile_step(1)

    def _prev_tile(self) -> None:
        self._tile_step(-1)

    def _toggle_overview(self) -> None:
        if self._grid is None or not self._image_shown():
            return
        self._grid.toggle_overview()
        self._apply_grid(zoom=True)

    def focusNextPrevChild(self, next: bool) -> bool:  # noqa: N802,A002
        """Tab / Shift+Tab step through grid tiles instead of moving keyboard focus."""
        self._tile_step(1 if next else -1)
        return True

    def _grid_blocked(self) -> bool:
        """True (with a status message) if completing now would skip unseen grid tiles."""
        g = self._grid
        if not self.grid_required or g is None or g.done:
            return False
        if self.session.lookup().problem is not None:
            return False  # the session refuses with its own message
        self._set_status(f"Grid search: {g.count_seen}/{len(g.tiles)} tiles seen. "
                         "Tab through every tile before completing.")
        return True

    def _update_title(self) -> None:
        s = self.session
        p = s.progress()
        done = p["complete"] + p["reject"] + p["skip"]
        g = self._grid
        grid = "" if g is None else (
            f" · {'whole slice' if g.current is None else f'tile {g.current + 1}/{len(g.tiles)}'}"
            f"{' (last)' if g.current == len(g.tiles) - 1 else ''}"
            f" · seen {g.count_seen}/{len(g.tiles)}")
        self.setWindowTitle(
            f"{s.project.project_id} · slice {s.index + 1}/{p['total']}{grid} · "
            f"{s.status() or 'unreviewed'} · complete {p['complete']} · reject {p['reject']} · "
            f"skip {p['skip']} · unreviewed {p['unreviewed']} · missing {p['missing']}")
        self.title_label.setText(self.windowTitle())
        self.progress_bar.setRange(0, max(1, p["total"]))
        self.progress_bar.setValue(done)

    # -- edits ------------------------------------------------------------
    def _on_canvas_changed(self) -> None:
        self.session.set_polygons([to_frame(p["points"], self._view) for p in self._polys])
        self._update_title()

    def delete_selected(self) -> None:
        i = self.canvas._selected
        if i is None or not (0 <= i < len(self._polys)):
            return
        del self._polys[i]
        self.canvas.set_selected(None)
        self._on_canvas_changed()
        self.canvas.update()

    def _ensure_sam(self) -> Any:
        if self._sam is None:
            self._set_status(f"Loading SAM ({self.sam_model_name})…")
            self.repaint()
            self._sam = load_sam_model(self.sam_model_name, device=self.device)
        return self._sam

    def _sam_add(self, cx: float, cy: float, side: int, **prompt: Any) -> None:
        """Run SAM on a ``side`` square of the frame centred on (cx, cy), frame pixels.

        ``prompt`` holds ``points`` or ``bboxes`` in frame pixels; they are shifted into the window.
        """
        s = self.session
        left, top, right, bottom = sam_window(cx, cy, s.current.frame_wh, size=side)
        if "points" in prompt:
            prompt = {"points": [[x - left, y - top] for x, y in prompt["points"]],
                      "point_labels": [1] * len(prompt["points"])}
        else:
            x1, y1, x2, y2 = prompt["bboxes"]
            prompt = {"bboxes": [x1 - left, y1 - top, x2 - left, y2 - top]}
        try:
            with Image.open(s.lookup().path) as im, tempfile.TemporaryDirectory() as tmp:
                tmp_jpg = Path(tmp) / "sam_window.jpg"
                im.convert("RGB").crop((left, top, right, bottom)).save(tmp_jpg, quality=95)
                draft = sam_polygon(tmp_jpg, model=self._ensure_sam(), size=right - left,
                                    device=self.device, sam_model=self.sam_model_name, **prompt)
            pts = [[px + left, py + top] for px, py in draft.points]
            s.set_polygons(s.polygons() + [pts])
            self.show_current(refit=False)
            self._set_status(f"Added SAM outline ({len(s.polygons())} total).")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "SAM failed", str(exc))

    def _on_point_seed(self, x: float, y: float) -> None:
        fx, fy = x + self._view[0], y + self._view[1]
        self._sam_add(fx, fy, 224, points=[[fx, fy]])

    def _on_box_seed(self, x1: float, y1: float, x2: float, y2: float) -> None:
        v = self._view
        fx1, fy1, fx2, fy2 = x1 + v[0], y1 + v[1], x2 + v[0], y2 + v[1]
        side = max(224, int(math.ceil(max(fx2 - fx1, fy2 - fy1) * 1.5)))
        self._sam_add((fx1 + fx2) / 2, (fy1 + fy2) / 2, side, bboxes=[fx1, fy1, fx2, fy2])

    # -- actions ----------------------------------------------------------
    def _save_blocked(self) -> bool:
        """True (with a status message) if the slice image is not on screen yet.

        A slice must never be reviewed unseen: the image has to have been pushed to the
        canvas. Frame problems are left to the session, which refuses with its own message.
        """
        if self.session.lookup().problem is not None:
            return False
        if self._shown_key is None or self._shown_key != self._want:
            self._set_status("Image not shown yet (still loading or unreadable); "
                             "cannot save this slice.")
            return True
        return False

    def _save(self, status: str, reason: Optional[str] = None) -> None:
        if self._save_blocked():
            return
        try:
            self.session.save(status, reason)
        except SaveRefused as e:
            if e.moved:
                self.show_current(refit=False)
            self._set_status(str(e))
            return
        moved = self.session.next_unreviewed()
        self.show_current()
        self._set_status(f"Saved {status}." + ("" if moved else " No more unreviewed slices."))

    def _complete(self) -> None:
        if self._save_blocked() or self._grid_blocked():
            return
        self._save("complete")

    def _skip(self) -> None:
        self._save("skip")

    def _reject(self) -> None:
        if self._save_blocked():
            return
        reason = self._ask_reason()
        if reason is not None:
            self._save("reject", reason or None)

    def _move(self, fn, none_msg: str) -> None:
        if not self._leave_ok():
            return
        if fn():
            self.show_current()
            self._set_status("")
        else:
            self.show_current(refit=False)
            self._set_status(none_msg)

    def _next(self) -> None:
        self._move(self.session.next_unreviewed, "No more unreviewed slices.")

    def _prev(self) -> None:
        self._move(self.session.prev, "No earlier slice.")

    def _recentre(self) -> None:
        if self.session.recentre_current():
            self.show_current()
            self._set_status("Re-centred. Check the slice, then press C.")
        else:
            self._set_status("No 624 slice can hold every outline. Reject this slice.")

    def _edit_settings(self) -> None:
        """Re-open roots/reviewer, rebuild the session on success and keep the slice index."""
        if not self._leave_ok():
            return
        old = self.session
        got = _ask_settings(self, old.local.survey_roots, old.local.reviewer)
        if got is None:
            return
        local = LocalSettings(got[0], got[1])
        try:
            new = ReviewSession(old.project_dir, local)
            save_local(old.project_dir, local)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Cannot apply settings", str(exc))
            return
        new.goto(old.index)
        self.session = new
        self._images.clear()
        self.show_current()
        self._set_status("Settings updated.")

    def _adopt(self) -> None:
        n = self.session.adopt_neighbours()
        self.show_current(refit=False)
        self._set_status(f"Adopted {n} neighbour outline(s).")

    # -- keys / closing ---------------------------------------------------
    def keyPressEvent(self, event) -> None:  # noqa: N802
        k = event.key()
        mods = event.modifiers()
        if not mods & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier):
            if k in _SAVE_KEYS and event.isAutoRepeat():
                return  # holding C/N/X/Space must not chain-complete slices
            if k == Qt.Key_Space and not mods & Qt.ShiftModifier:
                if not event.isAutoRepeat():
                    self.canvas.set_overlays_hidden(True)
                return
            if mods & Qt.ShiftModifier:
                if k in _SHIFT_KEYS:
                    getattr(self, _SHIFT_KEYS[k])()
                    return
                super().keyPressEvent(event)
                return
            if k in _KEYS:
                getattr(self, _KEYS[k])()
                return
            if k in _TOOL_KEYS:
                self.radios[_TOOL_KEYS[k]].setChecked(True)
                return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self.canvas.set_overlays_hidden(False)
            return
        super().keyReleaseEvent(event)

    def reject(self) -> None:
        if self._leave_ok():
            super().reject()

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._leave_ok():
            event.accept()
        else:
            event.ignore()


def _build_settings_dialog(parent, roots: list, reviewer: Optional[str] = None) -> QDialog:
    """Settings dialog; OK is refused (dialog stays open) until the input validates."""
    dlg = QDialog(parent)
    dlg.setWindowTitle("Slice project settings")
    edit = QPlainTextEdit("\n".join(str(r) for r in roots))
    add = QPushButton("Add folder…")

    def _add() -> None:
        d = QFileDialog.getExistingDirectory(dlg, "Add survey root")
        if d:
            edit.setPlainText((edit.toPlainText().rstrip() + "\n" + d).strip())

    add.clicked.connect(_add)
    name = QLineEdit(reviewer or getpass.getuser())
    box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)

    def _ok() -> None:
        try:
            dlg.settings = _read_settings(edit, name)
        except ValueError as e:
            QMessageBox.warning(dlg, "Slice project settings", str(e))
            return
        dlg.accept()

    box.accepted.connect(_ok)
    box.rejected.connect(dlg.reject)
    lay = QVBoxLayout(dlg)
    for w in (QLabel("Survey roots (one per line)"), edit, add, QLabel("Reviewer"), name, box):
        lay.addWidget(w)
    dlg.settings = None
    dlg.roots_edit, dlg.reviewer_edit, dlg.button_box = edit, name, box
    return dlg


def _read_settings(edit, name) -> LocalSettings:
    lines = [ln.strip() for ln in edit.toPlainText().splitlines() if ln.strip()]
    return validate_local([Path(ln) for ln in lines], name.text())


def _ask_settings(parent, roots: list, reviewer: Optional[str] = None) -> Optional[tuple]:
    """Ask for survey roots and a reviewer name; None if cancelled. Result is validated."""
    dlg = _build_settings_dialog(parent, roots, reviewer)
    if dlg.exec() != QDialog.Accepted or dlg.settings is None:
        return None
    return dlg.settings.survey_roots, dlg.settings.reviewer


_OPEN: dict = {}  # resolved project dir -> its review dialog (one session per review.jsonl)


def _old_blind_schema(project_dir: Path) -> Optional[str]:
    """The schema string of a dot / adjudication folder from an older version, else None.
    Without this such a folder falls through to the outline window's survey-root dialog."""
    path = Path(project_dir) / "project.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    schema = data.get("schema") if isinstance(data, dict) else None
    if isinstance(schema, str) and schema.startswith(
            ("symsorter.dot_project/", "symsorter.adjudication_project/")):
        return schema
    return None


def _is_dot_project(project_dir: Path) -> bool:
    path = Path(project_dir) / "project.json"
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    if not isinstance(data, dict):
        return False
    from symsorter.blind.dots import PROJECT_SCHEMA
    return data.get("schema") == PROJECT_SCHEMA


def _is_adjudication_project(project_dir: Path) -> bool:
    path = Path(project_dir) / "project.json"
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    if not isinstance(data, dict):
        return False
    from symsorter.blind.adjudication_files import PROJECT_SCHEMA
    return data.get("schema") == PROJECT_SCHEMA


def open_slice_project_dialog(parent, project_dir: Optional[Path] = None,
                              survey_roots: Optional[List[Path]] = None) -> Optional[QDialog]:
    """Open the Slice review window, the dot review window when ``project.json``
    is the current dot project schema, or the adjudication window for the current
    adjudication schema. An older dot / adjudication schema is refused with a message. ``survey_roots`` (e.g. from the command line)
    replace the project's saved roots and are saved; on a first open they prefill the
    settings dialog."""
    if project_dir is None:
        chosen = QFileDialog.getExistingDirectory(parent, "Open slice project")
        if not chosen:
            return None
        project_dir = Path(chosen)
    project_dir = Path(project_dir)
    key = str(project_dir.resolve())
    existing = _OPEN.get(key)
    if existing is not None and existing.isVisible():
        existing.raise_()
        existing.activateWindow()
        return existing
    if _is_dot_project(project_dir):
        try:
            from symsorter.ui.dot_review import DotReviewDialog
            dlg = DotReviewDialog(project_dir, parent)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(parent, "Cannot open slice project", str(exc))
            return None
        _OPEN[key] = dlg
        dlg.show()
        return dlg
    if _is_adjudication_project(project_dir):
        try:
            from symsorter.ui.adjudication import AdjudicationDialog
            dlg = AdjudicationDialog(project_dir, parent)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(parent, "Cannot open slice project", str(exc))
            return None
        _OPEN[key] = dlg
        dlg.show()
        return dlg
    old = _old_blind_schema(project_dir)
    if old is not None:
        QMessageBox.warning(
            parent, "Cannot open slice project",
            f"This folder was made by an older version ({old}). Blind folders are now "
            "symsorter.dot_project/2 / symsorter.adjudication_project/2: pull a new copy "
            "(SymSorter Review → Pull…) or ask for one.")
        return None
    try:
        local = load_local(project_dir)
        fresh = local is None
        if fresh:
            from symsorter.ui.frame_settings import load_frame_settings
            got = _ask_settings(parent, list(survey_roots) if survey_roots else load_frame_settings().survey_roots)
            if got is None:
                return None
            local = LocalSettings(got[0], got[1])
        changed = bool(survey_roots) and not fresh and list(survey_roots) != local.survey_roots
        if changed:
            local = LocalSettings(list(survey_roots), local.reviewer)
        session = ReviewSession(project_dir, local)  # validates the project before saving
        if fresh or changed:
            save_local(project_dir, local)
        dlg = SliceReviewDialog(session, parent)
    except Exception as exc:  # noqa: BLE001
        QMessageBox.warning(parent, "Cannot open slice project", str(exc))
        return None
    _OPEN[key] = dlg
    dlg.show_current()
    dlg.show()
    return dlg
