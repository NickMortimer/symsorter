"""Light review app: start window, settings, and pull/push.

Imports only the reviewing windows (and what they import). Polygon editing stays
in the full SymSorter.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import Qt, QSettings
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from symsorter.blind.reviewers import ID_RE
from symsorter.review_sync import Source, SyncError, list_projects, pull, push
from symsorter.ui.adjudication import AdjudicationDialog
from symsorter.ui.dot_review import DotReviewDialog
from symsorter.ui.review_window import open_review_session_dialog

_ORG = "symsorter"
_APP = "review"
_DOT = "symsorter.dot_project/2"
_ADJ = "symsorter.adjudication_project/2"
_OLD = "made by an older version; ask for a new folder — expected {schema}"
_OUTLINE = "Outline slice projects need the full SymSorter"
_NOT_A_PROJECT = (
    "This folder isn't a dot, adjudication or review-thumbs folder. Blind folders hold "
    "project.json; review-thumbs flight folders hold candidates.json (pick the flight folder "
    "itself, not its parent)."
)
_NO_CANDIDATES = (
    "This flight folder has no candidates.json yet: fetch it from deepthinker first "
    "(scripts/review-sync pull), then open the flight folder."
)
_NO_GOLDEN = "Review thumbs needs the golden library next to the flight: {parent}/golden is missing."
# Longer names first so adjudication_project is not read as adjudication.
_V1_NAMES = (
    "symsorter.adjudication_project",
    "symsorter.adjudication",
    "symsorter.dot_project",
    "symsorter.dot_review",
)
_OPEN: list = []


@dataclass(frozen=True)
class ReviewSettings:
    """What Settings stores. ``mode`` is ``folder`` or ``ssh``."""

    reviewer_id: str
    mode: str
    location: str
    local_root: Path


def default_local_root() -> Path:
    """Local folder for pulled projects. ``~/SymSorter Review``."""
    return Path("~/SymSorter Review").expanduser()


def _setting_text(store: QSettings, key: str, default: str = "") -> str:
    value = store.value(key, default)
    if value is None:
        return default
    return str(value)


def load_settings() -> ReviewSettings:
    """Settings for org ``symsorter``, app ``review``."""
    store = QSettings(_ORG, _APP)
    store.sync()
    mode = _setting_text(store, "mode", "folder")
    if mode not in ("folder", "ssh"):
        mode = "folder"
    root = _setting_text(store, "local_root", "")
    local_root = Path(root).expanduser() if root else default_local_root()
    return ReviewSettings(
        reviewer_id=_setting_text(store, "reviewer_id", "").strip(),
        mode=mode,
        location=_setting_text(store, "location", "").strip(),
        local_root=local_root,
    )


def save_settings(settings: ReviewSettings) -> None:
    """Write settings and flush them so the next window sees them."""
    store = QSettings(_ORG, _APP)
    store.setValue("reviewer_id", settings.reviewer_id)
    store.setValue("mode", settings.mode)
    store.setValue("location", settings.location)
    store.setValue("local_root", str(settings.local_root))
    store.sync()


def identity_text(reviewer_id: str) -> str:
    """Status line. Names never appear; only a registry id."""
    if ID_RE.fullmatch(reviewer_id or ""):
        return f"You are {reviewer_id}"
    return "Set your reviewer id in Settings"


def version_text() -> str:
    """Package version and the commit this build was made from.

    ``symsorter._build_info`` is written at package time. Without it, the
    installed package version and ``dev`` are shown.
    """
    try:
        import symsorter._build_info as info
    except ImportError:
        info = None
    if info is not None:
        return f"{info.VERSION} ({info.COMMIT})"
    version = "0.1.0"
    try:
        from importlib.metadata import PackageNotFoundError, version as pkg_version

        version = pkg_version("symsorter")
    except PackageNotFoundError:
        pass
    return f"{version} (dev)"


def _schema(folder: Path) -> str | None:
    path = Path(folder) / "project.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    schema = data.get("schema")
    return schema if isinstance(schema, str) else None


def _v1_expected(schema: str) -> str | None:
    """Expected v2 schema when ``schema`` is a v1 review or adjudication schema."""
    for name in _V1_NAMES:
        if schema == f"{name}/1":
            return f"{name}/2"
    return None


def route(folder: Path) -> str:
    """``dots``, ``adjudication``, or ``review``.

    A review flight has no ``project.json`` and its parent has ``golden/``.
    An outline slice project, and any other folder, is refused. A v1 schema
    is refused with the v2 schema named in the message.
    """
    folder = Path(folder)
    schema = _schema(folder)
    if schema == _DOT:
        return "dots"
    if schema == _ADJ:
        return "adjudication"
    if schema is not None:
        expected = _v1_expected(schema)
        if expected is not None:
            raise ValueError(_OLD.format(schema=expected))
        raise ValueError(_OUTLINE)
    if (folder / "candidates.json").is_file():
        if not (folder.parent / "golden").is_dir():
            raise ValueError(_NO_GOLDEN.format(parent=folder.parent))
        return "review"
    if (folder.parent / "golden").is_dir():
        raise ValueError(_NO_CANDIDATES)
    raise ValueError(_NOT_A_PROJECT)


def open_folder(parent, folder: Path):
    """Open ``folder`` by :func:`route`. Raises ``ValueError`` for a refusal."""
    kind = route(folder)
    try:
        if kind == "dots":
            dialog = DotReviewDialog(folder, parent)
        elif kind == "adjudication":
            dialog = AdjudicationDialog(folder, parent)
        else:
            return open_review_session_dialog(parent, folder)
    except Exception as exc:  # noqa: BLE001 - show the loader's message, don't crash
        QMessageBox.warning(parent, "SymSorter Review", str(exc))
        return None
    _OPEN.append(dialog)
    dialog.show()
    return dialog


def local_projects(root: Path) -> list[Path]:
    """Folders directly under ``root`` that Pull marked with ``.sync.json``."""
    root = Path(root)
    if not root.is_dir():
        return []
    found = [
        path
        for path in root.iterdir()
        if path.is_dir() and (path / ".sync.json").is_file()
    ]
    return sorted(found, key=lambda path: path.name)


def _choose_name(parent, title: str, names: list[str]) -> str | None:
    """Pick one name from a list. None if cancelled or the list is empty."""
    if not names:
        return None
    dialog = QDialog(parent)
    dialog.setWindowTitle(title)
    listing = QListWidget()
    listing.addItems(names)
    listing.setCurrentRow(0)
    buttons = QDialogButtonBox(
        QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
    )
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout = QVBoxLayout(dialog)
    layout.addWidget(listing)
    layout.addWidget(buttons)
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return None
    item = listing.currentItem()
    return None if item is None else item.text()


class SettingsDialog(QDialog):
    """Reviewer id, shared-folder or SSH source, and the local project folder."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        current = load_settings()
        self.id_edit = QLineEdit(current.reviewer_id)
        self.mode_box = QComboBox()
        self.mode_box.addItem("Shared folder", "folder")
        self.mode_box.addItem("SSH", "ssh")
        index = self.mode_box.findData(current.mode)
        if index >= 0:
            self.mode_box.setCurrentIndex(index)
        self.location_edit = QLineEdit(current.location)
        self.root_edit = QLineEdit(str(current.local_root))
        self.button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.button_box.accepted.connect(self.accept)
        self.button_box.rejected.connect(self.reject)
        form = QFormLayout()
        form.addRow("Reviewer id", self.id_edit)
        form.addRow("Mode", self.mode_box)
        form.addRow("Location", self.location_edit)
        form.addRow("Local folder", self.root_edit)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.button_box)

    def accept(self) -> None:
        """Save when the reviewer id matches ``ID_RE``; otherwise warn and stay open."""
        reviewer_id = self.id_edit.text().strip()
        if ID_RE.fullmatch(reviewer_id) is None:
            QMessageBox.warning(
                self,
                "Settings",
                "Reviewer id must look like R-7Q4K "
                "(R- and 4 characters, no 0, O, 1, I or L).",
            )
            return
        root = self.root_edit.text().strip()
        local_root = Path(root).expanduser() if root else default_local_root()
        save_settings(
            ReviewSettings(
                reviewer_id=reviewer_id,
                mode=str(self.mode_box.currentData()),
                location=self.location_edit.text().strip(),
                local_root=local_root,
            )
        )
        super().accept()


class StartWindow(QMainWindow):
    """Review thumbs, dots / adjudication, Pull, Push, and Settings."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("SymSorter Review")
        settings = load_settings()
        self.id_label = QLabel(identity_text(settings.reviewer_id))
        thumbs = QPushButton("Review thumbs\u2026")
        dots = QPushButton("Dots / adjudication\u2026")
        pull_button = QPushButton("Pull\u2026")
        push_button = QPushButton("Push\u2026")
        settings_button = QPushButton("Settings\u2026")
        thumbs.clicked.connect(self._review_thumbs)
        dots.clicked.connect(self._dots)
        pull_button.clicked.connect(self._pull)
        push_button.clicked.connect(self._push)
        settings_button.clicked.connect(self._edit_settings)
        self.version_label = QLabel(version_text())
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.addWidget(self.id_label)
        for button in (thumbs, dots, pull_button, push_button, settings_button):
            layout.addWidget(button)
        layout.addStretch(1)
        layout.addWidget(self.version_label)
        self.setCentralWidget(central)

    def _refresh_id(self) -> None:
        self.id_label.setText(identity_text(load_settings().reviewer_id))

    def _review_thumbs(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Open review flight folder")
        if not chosen:
            return
        try:  # routed like any folder: a blind folder picked here still opens the right window
            open_folder(self, Path(chosen))
        except ValueError as exc:
            QMessageBox.warning(self, "SymSorter Review", str(exc))

    def _dots(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self, "Open dots or adjudication folder"
        )
        if not chosen:
            return
        try:
            open_folder(self, Path(chosen))
        except ValueError as exc:
            QMessageBox.warning(self, "SymSorter Review", str(exc))

    def _edit_settings(self) -> None:
        dialog = SettingsDialog(self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._refresh_id()

    def _require_id(self, title: str) -> ReviewSettings | None:
        settings = load_settings()
        if ID_RE.fullmatch(settings.reviewer_id) is None:
            QMessageBox.warning(self, title, "Set your reviewer id in Settings")
            return None
        return settings

    def _pull(self) -> None:
        settings = self._require_id("Pull")
        if settings is None:
            return
        if not settings.location:
            QMessageBox.warning(self, "Pull", "Set the source location in Settings")
            return
        source = Source(settings.mode, settings.location)
        try:
            names = list_projects(source, settings.reviewer_id)
        except SyncError as exc:
            QMessageBox.warning(self, "Pull", str(exc))
            return
        if not names:
            QMessageBox.information(self, "Pull", "No projects for this reviewer")
            return
        chosen = _choose_name(self, "Pull", names)
        if chosen is None:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            local = pull(source, chosen, settings.local_root)
        except SyncError as exc:
            QMessageBox.warning(self, "Pull", str(exc))
            return
        finally:
            QApplication.restoreOverrideCursor()
        open_it = QMessageBox.question(
            self,
            "Pull",
            f"Open {chosen}?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if open_it != QMessageBox.StandardButton.Yes:
            return
        try:
            open_folder(self, local)
        except ValueError as exc:
            QMessageBox.warning(self, "Pull", str(exc))

    def _push(self) -> None:
        settings = self._require_id("Push")
        if settings is None:
            return
        projects = local_projects(settings.local_root)
        if not projects:
            QMessageBox.information(self, "Push", "No pulled projects to push")
            return
        # One project needs no chooser (the button can run without a second dialog).
        if len(projects) == 1:
            chosen = projects[0]
        else:
            name = _choose_name(self, "Push", [path.name for path in projects])
            if name is None:
                return
            chosen = settings.local_root / name
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            result = push(chosen, settings.reviewer_id)
        except SyncError as exc:
            QMessageBox.warning(self, "Push", str(exc))
            return
        finally:
            QApplication.restoreOverrideCursor()
        QMessageBox.information(self, "Push", result)


def main(argv=None) -> None:
    """Open a folder argument via :func:`route`, or show the start window.

    ``--selftest`` creates the start window, prints ``ok``, and exits 0.
    The Linux packaging smoke test uses that with an offscreen Qt platform.
    """
    args = [str(item) for item in (sys.argv[1:] if argv is None else argv)]
    program = sys.argv[0] if argv is None else "symsorter-review"
    selftest = "--selftest" in args
    qt_args = [item for item in args if item != "--selftest"]
    app = QApplication.instance() or QApplication([program, *qt_args])
    if selftest:
        window = StartWindow()
        window.show()
        print("ok", flush=True)
        sys.exit(0)
    positional = [item for item in qt_args if not item.startswith("-")]
    if positional:
        try:
            opened = open_folder(None, Path(positional[0]).expanduser())
        except ValueError as exc:
            QMessageBox.warning(None, "SymSorter Review", str(exc))
            return
        if opened is None:
            return
        sys.exit(app.exec())
    window = StartWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
