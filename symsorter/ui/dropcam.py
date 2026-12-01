"""Dropcam window: one station (clipboard burst + sample bursts) at a time, one row per burst,
pick the best frame of each burst (thin Qt shell over DropcamSession)."""
from __future__ import annotations

import getpass
from collections import OrderedDict
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QEvent, QObject, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QGridLayout, QHBoxLayout, QLabel,
    QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPushButton, QScrollArea, QSizePolicy,
    QVBoxLayout, QWidget,
)

from symsorter.dropcam.export import export_picks
from symsorter.dropcam.grouping import read_frame_classes, validate_group_regex
from symsorter.dropcam.session import (
    CLASSES_FILE, DropcamSession, DropcamSettings, NoClassifications, NotPickable, PicksFileError,
    load_settings,
)
from symsorter.dropcam.sharpness import SharpnessCache, load_thumbnail, sharpness

THUMB = 140
PREVIEW = 1600
ZOOM = 4000
_CACHE = 400
UNSORTED = "unsorted"
HELP = ("Click / Enter pick the best frame of its burst · X knock out · Shift+X knock out burst · "
        "U undo knock-out · 0 none usable in this burst · arrows move · N / PgDn next station · "
        "P / PgUp previous · hold Space big preview · Z zoom · R reload")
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
                      "warn": False, "current": False}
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
        if s["pick"]:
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
            it.setCheckState(Qt.Checked if n in initial.pick_classes else Qt.Unchecked)
            self.pick_list.addItem(it)
        form.addRow("Frames that can be picked (one per burst):", self.pick_list)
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
        self._user_moved = False   # cursor stops following the suggestion once the user moves
        self._score_sync = True    # load_async=False: compute scores at once (tests can switch off)
        self._confirm_clear: Optional[tuple] = None
        self.tiles: dict[str, FrameTile] = {}
        self._rows: list[tuple[str, list[str]]] = []   # (burst label, frames) in display order
        self.row_labels: list[QLabel] = []
        self._images: OrderedDict[str, QImage] = OrderedDict()
        self._pending: set[str] = set()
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
        self.grid.setAlignment(Qt.AlignTop | Qt.AlignLeft)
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
                           ("Next unfinished", self.next_unfinished),
                           ("None usable (0)", self.none_usable), ("Clear row", self.clear_row),
                           ("Reload (R)", self.reload), ("Settings…", self.edit_settings),
                           ("Export…", self.export)):
            b = QPushButton(text)
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(slot)
            nav.addWidget(b)
        root.addLayout(nav)
        self.setFocusPolicy(Qt.StrongFocus)

    # ---- group display -----------------------------------------------------
    def _class_of(self, f: str) -> str:
        return self.session.class_of(f) or UNSORTED

    def _first_target(self) -> Optional[str]:
        """Where the cursor goes: suggestion of the next unresolved row, else the first frame."""
        s, i = self.session, self.station_pos
        b = s.next_unresolved(i)
        if b is not None:
            return s.suggestion(i, b, self.cache.scores)
        return self._rows[0][1][0] if self._rows and self._rows[0][1] else None

    def show_station(self, pos: int) -> None:
        while self.grid.count():
            w = self.grid.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        self.tiles, self._rows, self.row_labels = {}, [], []
        self._user_moved = False
        self._confirm_clear = None
        s = self.session
        if not s.stations:
            self.station_pos = 0
            self.current_file = None
            self.preview.clear()
            self.header.setText("No frames matched the group regex — check Settings.")
            self.setWindowTitle(f"Dropcam — no stations — {s.folder.name}")
            self.warn_label.setText(" · ".join(s.problems))
            return
        self.station_pos = max(0, min(pos, len(s.stations) - 1))
        st = s.stations[self.station_pos]
        for r, burst in enumerate(st.bursts):
            label = s.row_label(self.station_pos, r)
            lab = QLabel(label)
            lab.setMinimumWidth(170)
            self.grid.addWidget(lab, r, 0)
            self.row_labels.append(lab)
            for c, f in enumerate(burst.files):
                t = FrameTile(f)
                t.clicked.connect(self._on_tile_clicked)
                t.setToolTip(f"{f}\n{self._class_of(f)}")
                self.grid.addWidget(t, r, c + 1)
                self.tiles[f] = t
                self._request(f, THUMB)
            self._rows.append((label, list(burst.files)))
        self._request_scores()
        self.current_file = None
        target = self._first_target()
        if target:
            self.select(target)
        self._refresh()

    def _refresh(self) -> None:
        s = self.session
        if not s.stations:
            return
        i = self.station_pos
        st = s.stations[i]
        picks = set(s.settings.pick_classes)
        chosen, suggested, warn = set(), set(), set(s.flagged(i))
        need = s.needed(i)
        parts = []
        for b in range(len(st.bursts)):
            mark = ""
            p = s.pick_of(i, b)
            if p:
                chosen.add(p)
                mark = " ✓" + (" (auto)" if s.is_auto(i, b) else "")
            elif b in need and s.none_usable(i, b):
                mark = " — none usable"
            elif b in need:
                sg = s.suggestion(i, b, self.cache.scores)
                if sg:
                    suggested.add(sg)
            if b < len(self.row_labels):
                self.row_labels[b].setText(s.row_label(i, b) + mark)
            if b in need:
                parts.append(s.role(i, b) + (mark or ": —"))
        for f, t in self.tiles.items():
            t.set_state(pick=f in chosen, knocked=s.knocked_out(f), suggest=f in suggested,
                        dim=self._class_of(f) not in picks, warn=f in warn,
                        current=f == self.current_file)
        n = len(s.stations)
        label = "no clipboard" if st.key == "none" else f"clipboard burst {st.key}"
        self.setWindowTitle(f"Dropcam — Station {st.index}/{n} ({label}) — {s.folder.name}")
        self.header.setText(f"Station {st.index}/{n} · {label} · {s.status(i)} · "
                            + (" · ".join(parts) or "nothing to pick") + f" · done {s.done_count()}/{n}")
        warns = list(s.problems)
        if s.unsorted:
            warns.append(f"{s.unsorted} frames not sorted yet")
        if s.ignored:
            warns.append(f"{len(s.ignored)} images don't match the group regex")
        if s.orphans:
            warns.append(f"{len(s.orphans)} saved picks are lost: their frame is gone (hover for the list)")
        if s.flagged(i):
            warns.append("A saved pick (red) is no longer in a class picked here — pick again")
        self.warn_label.setText(" · ".join(warns))
        self.warn_label.setToolTip("\n".join(o.get("file", "") for o in s.orphans))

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
            self.preview.setPixmap(QPixmap.fromImage(img).scaled(
                self.preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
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
        self._pool.start(_ImageJob(key, path, size, self._signals))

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
        s, i = self.session, self.station_pos
        files = [f for b in s.needed(i) for f in s.sample_files(i, b)]
        for f in self.cache.missing(files):
            if f"score:{f}" in self._pending:
                continue
            if not self._async:
                if self._score_sync:
                    self._on_score(f, sharpness(s.folder / f))
                continue
            self._pending.add(f"score:{f}")
            self._pool.start(_ScoreJob(f, s.folder / f, self._signals))

    def _on_score(self, name: str, score) -> None:
        self._pending.discard(f"score:{name}")
        self.cache.set(name, score)
        if name in self.tiles and self.session.stations:
            self._refresh()
            if not self._user_moved:
                target = self._first_target()
                if target and target != self.current_file:
                    self.select(target)
        if not any(k.startswith("score:") for k in self._pending):
            try:
                self.cache.save()
            except OSError:
                pass  # cache only

    # ---- actions -----------------------------------------------------------
    def _say(self, msg: str) -> None:
        self.status_label.setText(msg)

    def _guarded(self, fn) -> bool:
        """Run a session action: refusals go to the status line, save failures to a message."""
        if not self.session.stations:
            return False
        ok = False
        try:
            fn()
            ok = True
        except NotPickable as e:
            self._say(str(e))
        except OSError as e:
            QMessageBox.warning(self, "Dropcam", f"Could not save {self.session.folder / 'dropcam_picks.json'}:"
                                f"\n{e}\n\nNothing was changed. Is the drive read-only or full?")
        self._refresh()
        return ok

    def _advance(self) -> None:
        """After a pick: move to the suggestion of the next unresolved burst of this station."""
        s, i = self.session, self.station_pos
        b = s.next_unresolved(i)
        if b is not None:
            target = s.suggestion(i, b, self.cache.scores)
            if target:
                self.select(target)

    def _on_tile_clicked(self, name: str) -> None:
        self.select(name, by_user=True)
        self.pick_current()

    def pick_current(self) -> None:
        f = self.current_file
        if f is None:
            return

        def act():
            self.session.pick(self.station_pos, f)
            b = self.session.burst_of(self.station_pos, f)
            self._say(f"Picked {f} for {self.session.role(self.station_pos, b)}")
        if self._guarded(act):
            self._advance()
            self._refresh()

    def knock_current(self, burst: bool = False) -> None:
        f = self.current_file
        if f is None:
            return

        def act():
            if burst:
                auto = self.session.knock_out_burst(self.station_pos, self.session.burst_of(self.station_pos, f))
            else:
                auto = self.session.knock_out(self.station_pos, f)
            self._say(f"Only {auto} left — picked it" if auto else f"Knocked out {'burst' if burst else f}")
        self._guarded(act)

    def unknock_current(self) -> None:
        f = self.current_file
        if f:
            self._guarded(lambda: self.session.unknock(self.station_pos, f))

    def _current_burst(self) -> Optional[int]:
        if self.current_file is None or not self.session.stations:
            return None
        b = self.session.burst_of(self.station_pos, self.current_file)
        return b if b in self.session.needed(self.station_pos) else None

    def _confirm_drop_pick(self, b: int, what: str) -> bool:
        key = (self.station_pos, b)
        if self.session.pick_of(self.station_pos, b) is None or self._confirm_clear == key:
            self._confirm_clear = None
            return True
        self._confirm_clear = key
        self._say(f"This burst has a pick. Press again to {what}.")
        return False

    def none_usable(self) -> None:
        b = self._current_burst()
        if b is None:
            if self.session.stations:
                self._say("Move to a frame in a burst you pick from first.")
            return
        if not self._confirm_drop_pick(b, "mark it 'none usable'"):
            return

        def act():
            self.session.mark_none_usable(self.station_pos, b)
            self._say(f"{self.session.role(self.station_pos, b)}: none usable")
        if self._guarded(act):
            self._advance()
            self._refresh()

    def clear_row(self) -> None:
        b = self._current_burst()
        if b is None or not self._confirm_drop_pick(b, "clear it"):
            return
        self._guarded(lambda: self.session.clear(self.station_pos, b))

    def next_station(self) -> None:
        if self.session.stations and self.station_pos < len(self.session.stations) - 1:
            self.show_station(self.station_pos + 1)

    def prev_station(self) -> None:
        if self.station_pos > 0:
            self.show_station(self.station_pos - 1)

    def next_unfinished(self) -> None:
        n = len(self.session.stations)
        if n == 0:
            self._say("No stations.")
            return
        for k in range(1, n + 1):
            j = (self.station_pos + k) % n
            if self.session.status(j) != "done":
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
        ans = QMessageBox.question(self, "Export", "Also copy the picked frames to best_frames/?",
                                   QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel)
        if ans == QMessageBox.Cancel:
            return
        try:
            path, copied = export_picks(self.session, self.cache, copy_frames=ans == QMessageBox.Yes)
        except OSError as e:
            QMessageBox.warning(self, "Dropcam", f"Export failed:\n{e}")
            return
        self._say(f"Wrote {path}" + (f"; copied {copied} files to best_frames/" if copied else ""))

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
        if img.isNull():
            lab.setText("Can't read this frame")
        else:
            lab.setPixmap(QPixmap.fromImage(img))
        area.setWidget(lab)
        lay.addWidget(area)
        dlg.resize(1400, 1000)
        dlg.show()
        self.zoom = dlg

    def _move(self, dr: int, dc: int) -> None:
        if not self._rows or self.current_file is None:
            return
        r = next(k for k, (_, files) in enumerate(self._rows) if self.current_file in files)
        c = self._rows[r][1].index(self.current_file)
        if dc:
            flat = [f for _, files in self._rows for f in files]
            k = flat.index(self.current_file) + dc
            if 0 <= k < len(flat):
                self.select(flat[k], by_user=True)
            return
        r2 = r + dr
        if 0 <= r2 < len(self._rows):
            files = self._rows[r2][1]
            self.select(files[min(c, len(files) - 1)], by_user=True)

    # ---- keys / focus ------------------------------------------------------
    def keyPressEvent(self, e) -> None:  # noqa: N802
        k = e.key()
        shift = bool(e.modifiers() & Qt.ShiftModifier)
        if k == Qt.Key_Space:
            if not e.isAutoRepeat():
                self.top.hide()
            return
        actions = {
            Qt.Key_Return: self.pick_current, Qt.Key_Enter: self.pick_current,
            Qt.Key_X: lambda: self.knock_current(burst=shift), Qt.Key_U: self.unknock_current,
            Qt.Key_0: self.none_usable, Qt.Key_N: self.next_station, Qt.Key_PageDown: self.next_station,
            Qt.Key_P: self.prev_station, Qt.Key_PageUp: self.prev_station, Qt.Key_R: self.reload,
            Qt.Key_Left: lambda: self._move(0, -1), Qt.Key_Right: lambda: self._move(0, 1),
            Qt.Key_Up: lambda: self._move(-1, 0), Qt.Key_Down: lambda: self._move(1, 0),
            Qt.Key_Z: self.open_zoom,
        }
        fn = actions.get(k)
        if k != Qt.Key_0:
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
            try:
                changed = self.session.reload_if_changed()
            except (OSError, ValueError):
                changed = False  # half-written classifications.json; next activation retries
            if changed:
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
            clip = next((n for n in names if "clipboard" in n.lower()), names[0] if names else "")
            settings = ask_settings(parent, names, DropcamSettings(clipboard_class=clip, pick_classes=list(names)))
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
