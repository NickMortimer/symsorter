"""Dropcam window: pick the best bottom frame per station (thin Qt shell over DropcamSession)."""
from __future__ import annotations

import getpass
from collections import OrderedDict
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QEvent, QObject, QRunnable, QSize, Qt, QThreadPool, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QGridLayout, QHBoxLayout,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPushButton, QScrollArea,
    QSizePolicy, QVBoxLayout, QWidget,
)

from symsorter.dropcam.export import export_picks
from symsorter.dropcam.grouping import read_frame_classes, validate_group_regex
from symsorter.dropcam.session import (
    CLASSES_FILE, DropcamSession, DropcamSettings, NoClassifications, NotPickable, PicksFileError,
    guess_settings, load_settings,
)
from symsorter.dropcam.sharpness import SharpnessCache, load_thumbnail, sharpness

THUMB = 140
PREVIEW = 1600
_CACHE = 400
HELP = ("Click / Enter pick (on a clipboard frame: use as station photo) · X knock out · "
        "Shift+X knock out group · U undo knock-out · 0 no usable frame · arrows move · "
        "N / PgDn next station · P / PgUp previous · hold Space big preview · Z zoom · R reload")
ZOOM = 4000
_OPEN: dict[str, "DropcamWindow"] = {}


def _to_qimage(im) -> QImage:
    if im is None:
        return QImage()
    w, h = im.size
    return QImage(im.tobytes(), w, h, w * 3, QImage.Format_RGB888).copy()


class _Signals(QObject):
    image = Signal(str, QImage)
    score = Signal(str, object)


class _ImageJob(QRunnable):
    def __init__(self, key: str, path: Path, size: int, signals: _Signals) -> None:
        super().__init__()
        self.key, self.path, self.size, self.signals = key, path, size, signals

    def run(self) -> None:
        img = _to_qimage(load_thumbnail(self.path, self.size))
        try:
            self.signals.image.emit(self.key, img)
        except RuntimeError:  # window closed meanwhile
            pass


class _ScoreJob(QRunnable):
    def __init__(self, name: str, path: Path, signals: _Signals) -> None:
        super().__init__()
        self.name, self.path, self.signals = name, path, signals

    def run(self) -> None:
        s = sharpness(self.path)
        try:
            self.signals.score.emit(self.name, s)
        except RuntimeError:
            pass


class FrameTile(QWidget):
    clicked = Signal(str)

    def __init__(self, name: str, parent=None) -> None:
        super().__init__(parent)
        self.name = name
        self.pixmap: Optional[QPixmap] = None
        self.state = {"pick": False, "knocked": False, "dim": False, "suggest": False,
                      "warn": False, "current": False, "photo": False}
        self.setFixedSize(THUMB + 6, THUMB * 3 // 4 + 6)
        self.setToolTip(name)

    def set_state(self, **kw) -> None:
        self.state.update(kw)
        self.update()

    def mousePressEvent(self, e) -> None:  # noqa: N802
        if e.button() == Qt.LeftButton:
            self.clicked.emit(self.name)

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        r = self.rect().adjusted(3, 3, -3, -3)
        p.fillRect(self.rect(), QColor(40, 40, 40))
        if self.pixmap is not None and not self.pixmap.isNull():
            pm = self.pixmap.scaled(r.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            p.drawPixmap(r.x() + (r.width() - pm.width()) // 2, r.y() + (r.height() - pm.height()) // 2, pm)
        s = self.state
        if s["dim"] or s["knocked"]:
            p.fillRect(r, QColor(0, 0, 0, 150))
        if s["knocked"]:
            p.setPen(QPen(QColor(230, 60, 60), 4))
            p.drawLine(r.topLeft(), r.bottomRight())
            p.drawLine(r.topRight(), r.bottomLeft())
        if s["suggest"] and not s["pick"]:
            p.setPen(QPen(QColor(120, 200, 255), 3, Qt.DashLine))
            p.drawRect(r)
        if s["warn"]:
            p.setPen(QPen(QColor(230, 60, 60), 3))
            p.drawRect(r)
        if s["pick"] or s["photo"]:
            p.setPen(QPen(QColor(255, 210, 0), 4))
            p.drawRect(r)
            f = QFont()
            f.setPointSize(20)
            p.setFont(f)
            p.drawText(r.adjusted(4, 0, 0, 0), Qt.AlignLeft | Qt.AlignTop, "★")
        if s["current"]:
            p.setPen(QPen(QColor(255, 255, 255), 2))
            p.drawRect(self.rect().adjusted(0, 0, -1, -1))
        p.end()


class DropcamSettingsDialog(QDialog):
    def __init__(self, class_names: list[str], initial: DropcamSettings, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Dropcam settings")
        form = QFormLayout(self)
        self.regex_edit = QLineEdit(initial.group_regex)
        self.regex_edit.setToolTip("Regex with one capture group giving the group number, e.g. 0162")
        form.addRow("Group number regex:", self.regex_edit)
        self.error_label = QLabel("")
        self.error_label.setStyleSheet("color: #d33")
        form.addRow("", self.error_label)
        self.clip_combo = QComboBox()
        self.clip_combo.addItems(class_names)
        if initial.clipboard_class in class_names:
            self.clip_combo.setCurrentText(initial.clipboard_class)
        form.addRow("Clipboard class (starts a station):", self.clip_combo)
        self.pick_list = QListWidget()
        for n in class_names:
            it = QListWidgetItem(n)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if n in initial.pickable_classes else Qt.Unchecked)
            self.pick_list.addItem(it)
        form.addRow("Bottom class(es) (can be picked):", self.pick_list)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.ok_button = buttons.button(QDialogButtonBox.Ok)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.regex_edit.textChanged.connect(self._validate)
        self._validate()

    def _validate(self) -> None:
        err = validate_group_regex(self.regex_edit.text())
        self.error_label.setText(err or "")
        self.ok_button.setEnabled(err is None)

    def settings(self) -> DropcamSettings:
        picks = [self.pick_list.item(i).text() for i in range(self.pick_list.count())
                 if self.pick_list.item(i).checkState() == Qt.Checked]
        return DropcamSettings(self.regex_edit.text(), self.clip_combo.currentText(), picks)


def ask_settings(parent, class_names: list[str], initial: DropcamSettings) -> Optional[DropcamSettings]:
    dlg = DropcamSettingsDialog(class_names, initial, parent)
    return dlg.settings() if dlg.exec() == QDialog.Accepted else None


class DropcamWindow(QDialog):
    def __init__(self, session: DropcamSession, parent=None, *, load_async: bool = True) -> None:
        super().__init__(parent)
        self.setWindowFlag(Qt.Window, True)
        self.session, self._async = session, load_async
        self.cache = SharpnessCache.load(session.folder)
        self.station_pos = 0
        self.current_file: Optional[str] = None
        self.zoom: Optional[QDialog] = None
        self._user_moved = False  # current frame stops following the suggestion once the user moves
        self._score_sync = True   # load_async=False: compute scores immediately (tests can turn off)
        self._confirm_clear: Optional[int] = None
        self.tiles: dict[str, FrameTile] = {}
        self._rows: list[list[str]] = []
        self._images: OrderedDict[str, QImage] = OrderedDict()
        self._pending: set[str] = set()
        self._jobs: set[QRunnable] = set()
        self._signals = _Signals(self)
        self._signals.image.connect(self._on_image)
        self._signals.score.connect(self._on_score)
        self._pool = QThreadPool.globalInstance()
        self.resize(1500, 1000)

        root = QVBoxLayout(self)
        self.header = QLabel("")
        bold = QFont()
        bold.setBold(True)
        self.header.setFont(bold)
        root.addWidget(self.header)
        self.warn_label = QLabel("")
        self.warn_label.setStyleSheet("color: #d80")
        self.warn_label.setWordWrap(True)
        root.addWidget(self.warn_label)

        self.top = QWidget()
        top = QHBoxLayout(self.top)
        top.setContentsMargins(0, 0, 0, 0)
        self.grid_host = QWidget()
        self.grid = QGridLayout(self.grid_host)
        self.grid.setSpacing(4)
        self.grid.setSizeConstraint(QGridLayout.SetMinimumSize)
        scroll = QScrollArea()
        scroll.setWidget(self.grid_host)
        scroll.setWidgetResizable(True)
        scroll.setFocusPolicy(Qt.NoFocus)
        top.addWidget(scroll, stretch=1)
        root.addWidget(self.top, stretch=3)

        self.preview = QLabel("")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumHeight(300)
        self.preview.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.preview.setStyleSheet("background: #111; color: #aaa")
        root.addWidget(self.preview, stretch=2)

        self.status_label = QLabel(HELP)
        self.status_label.setWordWrap(True)
        root.addWidget(self.status_label)
        nav = QHBoxLayout()
        for text, slot in (("◀ Prev (P)", self.prev_station), ("Next (N) ▶", self.next_station),
                           ("Next unreviewed", self.next_unreviewed), ("No usable frame (0)", self.no_usable),
                           ("Clear station", self.clear_station), ("Reload (R)", self.reload),
                           ("Settings…", self.edit_settings), ("Export…", self.export)):
            b = QPushButton(text)
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(slot)
            nav.addWidget(b)
        root.addLayout(nav)
        self.setFocusPolicy(Qt.StrongFocus)

    # ---- station display ---------------------------------------------------
    def _station(self):
        return self.session.stations[self.station_pos]

    def show_station(self, pos: int) -> None:
        while self.grid.count():
            w = self.grid.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        self.tiles = {}
        self._rows = []
        self._user_moved = False
        self._confirm_clear = None
        if not self.session.stations:
            self.station_pos = 0
            self.current_file = None
            self.preview.clear()
            self.header.setText("No frames matched the group regex — check Settings.")
            self.setWindowTitle(f"Dropcam — no stations — {self.session.folder.name}")
            self.warn_label.setText(" · ".join(self.session.problems))
            return
        self.station_pos = max(0, min(pos, len(self.session.stations) - 1))
        st = self._station()
        rows = []
        if st.clipboard_files:
            rows.append(("clipboard", list(st.clipboard_files)))
        rows += [(g.key, list(g.files)) for g in st.groups]
        for r, (label, files) in enumerate(rows):
            lab = QLabel(label)
            lab.setMinimumWidth(70)
            self.grid.addWidget(lab, r, 0)
            for c, f in enumerate(files):
                t = FrameTile(f)
                t.clicked.connect(self._on_tile_clicked)
                self.grid.addWidget(t, r, c + 1)
                self.tiles[f] = t
                self._request(f, THUMB)
            self._rows.append(files)
        self._request_scores()
        sugg = self.session.pick_of(self.station_pos) or self.session.suggestion(self.station_pos, self.cache.scores)
        first = sugg or (self._rows[0][0] if self._rows and self._rows[0] else None)
        self.current_file = None
        if first:
            self.select(first)
        self._refresh()

    def _refresh(self) -> None:
        if not self.session.stations:
            return
        i, s = self.station_pos, self.session
        st = self._station()
        pick = s.pick_of(i)
        sugg = s.suggestion(i, self.cache.scores)
        photo = s.photo(i, self.cache.scores)
        warn = set(s.conflicts(i)) | set(s.flagged(i))
        clip = set(st.clipboard_files)
        for f, t in self.tiles.items():
            t.set_state(pick=f == pick, knocked=s.knocked_out(f), suggest=f == sugg and pick is None,
                        dim=f not in st.pickable and f not in clip, warn=f in warn,
                        current=f == self.current_file, photo=f == photo)
        status = {"picked": "picked ✓" + (" (auto)" if s.is_auto(i) else ""),
                  "no_usable": "no usable frame", "unreviewed": "unreviewed"}[s.status(i)]
        n = len(s.stations)
        label = "no clipboard" if st.key == "none" else f"clipboard group {st.key}"
        self.setWindowTitle(f"Dropcam — Station {st.index}/{n} ({label}) — {s.folder.name}")
        self.header.setText(f"Station {st.index}/{n} · {label} · {status} · done {s.done_count()}/{n}")
        warns = list(s.problems)
        if s.unsorted:
            warns.append(f"{s.unsorted} frames not sorted yet")
        if s.ignored:
            warns.append(f"{len(s.ignored)} files don't match the group regex")
        if s.orphans:
            warns.append(f"{len(s.orphans)} saved entries are lost: they no longer match a frame or "
                         "station (hover for the list)")
        if s.conflicts(i):
            warns.append("This station has more than one saved pick (red) — pick one")
        if s.flagged(i):
            warns.append("The saved pick (red) is no longer a bottom frame — pick again")
        self.warn_label.setText(" · ".join(warns))
        self.warn_label.setToolTip("\n".join(
            f"{o['kind']}: " + (o.get("file") or "") + (f" (station {o['station']})" if o.get("station") else "")
            for o in s.orphans))

    # ---- selection / preview -----------------------------------------------
    def select(self, name: str, by_user: bool = False) -> None:
        if name not in self.tiles:
            return
        if by_user:
            self._user_moved = True
        self.current_file = name
        for f, t in self.tiles.items():
            t.set_state(current=f == name)
        self._show_preview()

    def _show_preview(self) -> None:
        f = self.current_file
        if f is None:
            self.preview.clear()
            return
        img = self._images.get(f"{PREVIEW}:{f}") or self._images.get(f"{THUMB}:{f}")
        if img is not None and not img.isNull():
            pm = QPixmap.fromImage(img).scaled(self.preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.preview.setPixmap(pm)
        else:
            self.preview.setText(f"loading {f} …")
        self._request(f, PREVIEW)

    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        self._show_preview()

    # ---- async loading -----------------------------------------------------
    def _request(self, name: str, size: int) -> None:
        key = f"{size}:{name}"
        if key in self._images:
            self._images.move_to_end(key)
            if size == THUMB and name in self.tiles:
                self.tiles[name].pixmap = QPixmap.fromImage(self._images[key])
                self.tiles[name].update()
            return
        if key in self._pending:
            return
        path = self.session.folder / name
        if not self._async:
            self._on_image(key, _to_qimage(load_thumbnail(path, size)))
            return
        self._pending.add(key)
        job = _ImageJob(key, path, size, self._signals)
        self._pool.start(job)

    def _on_image(self, key: str, img: QImage) -> None:
        self._pending.discard(key)
        self._images[key] = img
        self._images.move_to_end(key)
        while len(self._images) > _CACHE:
            self._images.popitem(last=False)
        size, name = key.split(":", 1)
        if int(size) == THUMB and name in self.tiles:
            self.tiles[name].pixmap = QPixmap.fromImage(img)
            self.tiles[name].update()
        if name == self.current_file:
            pm = QPixmap.fromImage(img)
            if not pm.isNull():
                self.preview.setPixmap(pm.scaled(self.preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _request_scores(self) -> None:
        st = self._station()
        for f in self.cache.missing(list(st.clipboard_files) + list(st.pickable)):
            if f"score:{f}" in self._pending:
                continue
            if not self._async:
                if self._score_sync:
                    self._on_score(f, sharpness(self.session.folder / f))
                continue
            self._pending.add(f"score:{f}")
            self._pool.start(_ScoreJob(f, self.session.folder / f, self._signals))

    def _on_score(self, name: str, score) -> None:
        self._pending.discard(f"score:{name}")
        self.cache.set(name, score)
        if name in self.tiles and self.session.stations:
            self._refresh()
            i = self.station_pos
            if not self._user_moved and self.session.pick_of(i) is None:
                sugg = self.session.suggestion(i, self.cache.scores)
                if sugg and sugg != self.current_file:
                    self.select(sugg)
        if not any(k.startswith("score:") for k in self._pending):
            try:
                self.cache.save()
            except OSError:
                pass  # cache only; scores are recomputed next time

    # ---- actions -----------------------------------------------------------
    def _say(self, msg: str) -> None:
        self.status_label.setText(msg)

    def _guarded(self, fn) -> None:
        """Run a session action: refusals go to the status line, save failures to a message."""
        if not self.session.stations:
            return
        try:
            fn()
        except NotPickable as e:
            self._say(str(e))
        except OSError as e:
            QMessageBox.warning(self, "Dropcam", f"Could not save {self.session.folder / 'dropcam_picks.json'}:"
                                f"\n{e}\n\nNothing was changed. Is the drive read-only or full?")
        self._refresh()

    def _on_tile_clicked(self, name: str) -> None:
        self.select(name, by_user=True)
        self.pick_current()

    def pick_current(self) -> None:
        f, i = self.current_file, self.station_pos
        if f is None:
            return

        def act():
            if f in self._station().clipboard_files:
                self.session.set_photo(i, f)
                self._say(f"Station photo set to {f}")
            else:
                self.session.pick(i, f)
                self._say(f"Picked {f}")
        self._guarded(act)

    def knock_current(self, group: bool = False) -> None:
        f, i = self.current_file, self.station_pos
        if f is None:
            return

        def act():
            if group:
                key = next((g.key for g in self._station().groups if f in g.files), "")
                auto = self.session.knock_out_group(i, key)
            else:
                auto = self.session.knock_out(i, f)
            self._say(f"Only {auto} left — picked it" if auto else f"Knocked out {'group' if group else f}")
        self._guarded(act)

    def unknock_current(self) -> None:
        if self.current_file:
            self._guarded(lambda: self.session.unknock(self.station_pos, self.current_file))

    def _confirm_drop_pick(self, what: str) -> bool:
        """A confirmed pick is only replaced on a second press."""
        i = self.station_pos
        if self.session.pick_of(i) is None or self._confirm_clear == i:
            self._confirm_clear = None
            return True
        self._confirm_clear = i
        self._say(f"This station has a pick. Press again to {what}.")
        return False

    def no_usable(self) -> None:
        if not self.session.stations or not self._confirm_drop_pick("mark it 'no usable frame'"):
            return

        def act():
            self.session.mark_no_usable(self.station_pos)
            self._say("Marked: no usable frame")
        self._guarded(act)

    def clear_station(self) -> None:
        if not self.session.stations or not self._confirm_drop_pick("clear it"):
            return
        self._guarded(lambda: self.session.clear(self.station_pos))

    def open_zoom(self) -> None:
        f = self.current_file
        if f is None:
            return
        if self.zoom is not None:
            self.zoom.close()
        dlg = QDialog(self)
        dlg.setWindowTitle(f"Zoom — {f}")
        lay = QVBoxLayout(dlg)
        area = QScrollArea()
        lab = QLabel()
        img = _to_qimage(load_thumbnail(self.session.folder / f, ZOOM))
        lab.setPixmap(QPixmap.fromImage(img)) if not img.isNull() else lab.setText("Can't read this frame")
        area.setWidget(lab)
        lay.addWidget(area)
        dlg.resize(1400, 1000)
        dlg.show()
        self.zoom = dlg
    def next_station(self) -> None:
        if self.session.stations and self.station_pos < len(self.session.stations) - 1:
            self.show_station(self.station_pos + 1)

    def prev_station(self) -> None:
        if self.station_pos > 0:
            self.show_station(self.station_pos - 1)

    def next_unreviewed(self) -> None:
        n = len(self.session.stations)
        if n == 0:
            self._say("No stations.")
            return
        for k in range(1, n + 1):
            j = (self.station_pos + k) % n
            if self.session.status(j) == "unreviewed":
                self.show_station(j)
                return
        self._say("Every station is done.")

    def reload(self) -> None:
        self.session.reload()
        self.show_station(self.station_pos)
        self._say("Reloaded classifications.json")

    def edit_settings(self) -> None:
        got = ask_settings(self, self.session.class_names, self.session.settings)
        if got is not None:
            try:
                self.session.apply_settings(got)
            except OSError as e:
                QMessageBox.warning(self, "Dropcam", f"Could not save settings:\n{e}")
            self.show_station(0)

    def export(self) -> None:
        ans = QMessageBox.question(self, "Export", "Also copy the best frames and station photos "
                                   "to best_frames/?", QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel)
        if ans == QMessageBox.Cancel:
            return
        path, copied = export_picks(self.session, self.cache, copy_frames=ans == QMessageBox.Yes)
        self._say(f"Wrote {path}" + (f"; copied {copied} files to best_frames/" if copied else ""))

    def _move(self, dr: int, dc: int) -> None:
        if not self._rows or self.current_file is None:
            return
        r = next(k for k, row in enumerate(self._rows) if self.current_file in row)
        c = self._rows[r].index(self.current_file)
        if dc:
            flat = [f for row in self._rows for f in row]
            k = flat.index(self.current_file) + dc
            if 0 <= k < len(flat):
                self.select(flat[k], by_user=True)
            return
        r2 = r + dr
        if 0 <= r2 < len(self._rows):
            self.select(self._rows[r2][min(c, len(self._rows[r2]) - 1)], by_user=True)

    # ---- keys / focus ------------------------------------------------------
    def keyPressEvent(self, e) -> None:  # noqa: N802
        k, shift = e.key(), bool(e.modifiers() & Qt.ShiftModifier)
        if k == Qt.Key_Space:
            if not e.isAutoRepeat():
                self.top.hide()
            return
        actions = {
            Qt.Key_Return: self.pick_current, Qt.Key_Enter: self.pick_current,
            Qt.Key_X: lambda: self.knock_current(group=shift), Qt.Key_U: self.unknock_current,
            Qt.Key_0: self.no_usable, Qt.Key_N: self.next_station, Qt.Key_PageDown: self.next_station,
            Qt.Key_P: self.prev_station, Qt.Key_PageUp: self.prev_station, Qt.Key_R: self.reload,
            Qt.Key_Left: lambda: self._move(0, -1), Qt.Key_Right: lambda: self._move(0, 1),
            Qt.Key_Up: lambda: self._move(-1, 0), Qt.Key_Down: lambda: self._move(1, 0),
            Qt.Key_Z: self.open_zoom,
        }
        fn = actions.get(k)
        if k not in (Qt.Key_0,):
            self._confirm_clear = None
        if fn is None:
            super().keyPressEvent(e)
            return
        fn()

    def keyReleaseEvent(self, e) -> None:  # noqa: N802
        if e.key() == Qt.Key_Space and not e.isAutoRepeat():
            self.top.show()
            return
        super().keyReleaseEvent(e)

    def changeEvent(self, e) -> None:  # noqa: N802
        super().changeEvent(e)
        if e.type() == QEvent.ActivationChange and self.isActiveWindow():
            if self.session.reload_if_changed():
                self.show_station(self.station_pos)
                self._say("classifications.json changed — stations reloaded")

    def reject(self) -> None:
        self.close()  # Escape: really close (save cache, forget window), don't just hide

    def closeEvent(self, e) -> None:  # noqa: N802
        try:
            self.cache.save()
        except OSError:
            pass
        for key, w in list(_OPEN.items()):
            if w is self:
                del _OPEN[key]
        super().closeEvent(e)


def open_dropcam_dialog(parent, folder: Optional[Path] = None, *, load_async: bool = True) -> Optional[DropcamWindow]:
    if folder is None:
        chosen = QFileDialog.getExistingDirectory(parent, "Open dropcam folder")
        if not chosen:
            return None
        folder = Path(chosen)
    folder = Path(folder)
    key = str(folder.resolve())
    existing = _OPEN.get(key)
    if existing is not None and existing.isVisible():
        existing.raise_()
        existing.activateWindow()
        return existing
    try:
        if not (folder / CLASSES_FILE).exists():
            raise NoClassifications("Sort the folder and save in the main window first (no classifications.json).")
        settings = load_settings(folder)
        if settings is None:
            names = read_frame_classes(folder / CLASSES_FILE)[0]
            settings = ask_settings(parent, names, guess_settings(names))
            if settings is None:
                return None
            session = DropcamSession.open(folder, settings, user=getpass.getuser())
        else:
            session = DropcamSession.open(folder, user=getpass.getuser())
    except (NoClassifications, PicksFileError) as e:
        QMessageBox.warning(parent, "Dropcam", str(e))
        return None
    except OSError as e:
        QMessageBox.warning(parent, "Dropcam", f"Could not save dropcam_picks.json in {folder}:\n{e}")
        return None
    win = DropcamWindow(session, parent, load_async=load_async)
    _OPEN[key] = win
    win.show_station(0)
    win.show()
    return win
