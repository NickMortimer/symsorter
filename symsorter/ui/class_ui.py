from PySide6.QtGui import QAction, QKeySequence, QShortcutEvent
from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from pathlib import Path
import os

from symsorter import keymap
from symsorter.core.class_manager import ClassManager, class_id_text, displayed_class_name

FILLER_ROLE = Qt.UserRole + 42


def last_used_after_reload(previous_classes, previous_idx, new_classes):
    """Index to keep after a class reload.

    ``remove`` and ``move`` leave ``last_used_class_idx`` alone. A reload
    keeps it only while that index still names the same class.
    """
    if not isinstance(previous_idx, int) or previous_idx < 0:
        return None
    if previous_idx >= len(previous_classes) or previous_idx >= len(new_classes):
        return None
    if previous_classes[previous_idx] != new_classes[previous_idx]:
        return None
    return previous_idx


def class_bindings(window):
    """Grid bindings for the classes the window is showing, plus warnings."""
    classes = list(getattr(window, "classes", None) or [])
    manager = getattr(window, "_classes", None)
    if manager is not None and list(manager.classes) == classes:
        return manager.bindings("grid")
    # Backup restore fills the window lists without going through ClassManager.
    # Set the fields directly so a duplicate name does not raise.
    temp = ClassManager()
    temp.classes = [str(name) for name in classes]
    keystrokes = getattr(window, "class_keystrokes", {}) or {}
    for idx in range(len(temp.classes)):
        raw = str(keystrokes.get(idx, "") or "").strip()
        if raw:
            temp.class_keystrokes[idx] = raw
    return temp.bindings("grid")


def canonical_key(sequence):
    """Qt shortcut text folded to keymap spelling (``Del`` -> ``Delete``)."""
    text = sequence.toString(QKeySequence.PortableText)
    if not text:
        return ""
    try:
        return keymap.normalise_key(text)
    except ValueError:
        return text


def note_class_file_redirect(window, original, written) -> None:
    """Status bar: a text class file was left in place and YAML was written beside it."""
    bar = window.statusBar() if hasattr(window, "statusBar") else None
    if bar is None or written is None:
        return
    bar.showMessage(
        f"Saved classes to {Path(written).name}; left {Path(original).name} unchanged"
    )


def show_binding_warnings(window, warnings):
    for warning in warnings:
        print(warning)
    if not warnings:
        return
    bar = window.statusBar() if hasattr(window, "statusBar") else None
    if bar is not None:
        bar.showMessage("; ".join(warnings))


def action_name(action):
    name = action.objectName()
    if name:
        return name
    return action.text().replace("&", "")


def report_ambiguous_shortcut(window, sequence):
    """Status bar: ``Key <key> is bound twice: <action names>``."""
    key = canonical_key(sequence)
    if not key:
        return
    names = []
    for action in window.findChildren(QAction):
        for shortcut in action.shortcuts():
            if canonical_key(shortcut) == key:
                label = action_name(action)
                if label:
                    names.append(label)
                break
    message = f"Key {key} is bound twice: {', '.join(names)}"
    bar = window.statusBar() if hasattr(window, "statusBar") else None
    if bar is not None:
        bar.showMessage(message)


class AmbiguousShortcutFilter(QObject):
    """QAction has no ``activatedAmbiguously``; Qt sends a Shortcut event instead."""

    def __init__(self, window):
        super().__init__(window)
        self._window = window

    def eventFilter(self, watched, event):
        if (
            event.type() == QEvent.Type.Shortcut
            and isinstance(event, QShortcutEvent)
            and event.isAmbiguous()
        ):
            report_ambiguous_shortcut(self._window, event.key())
        return False


class ClassUIMixin:
    def update_class_info_label(self):
        label = getattr(self, "class_info_label", None)
        if not label:
            return
        size_name = getattr(self, "current_size_name", "Medium")
        crop_name = getattr(self, "current_crop_name", "none")
        cache = getattr(self, "_cache", None)
        cache_len = len(cache.image_cache) if cache is not None else 0
        master_len = len(getattr(cache, "master_cache", {})) if cache is not None else 0
        cache_mb = getattr(cache, "bytes_used", 0) / 1e6 if cache is not None else 0
        if getattr(self, "classes", []):
            label.setText(
                f"Classes loaded: {len(self.classes)}\n"
                f"Thumbnail size: {size_name} (Ctrl+/-) | "
                f"Crop: {crop_name} (Shift+Ctrl+/-) | "
                f"Cache: {cache_len} thumbs, {master_len} masters ({cache_mb:.0f} MB)"
            )
        else:
            label.setText(
                f"No classes loaded\n"
                f"Thumbnail size: {size_name} (Ctrl+/-) | "
                f"Crop: {crop_name} (Shift+Ctrl+/-) | "
                f"Cache: {cache_len} thumbs, {master_len} masters ({cache_mb:.0f} MB)"
            )

    def apply_class_manager(self, previous_classes, previous_idx):
        """Mirror ``_classes`` onto the window and fix ``last_used_class_idx``."""
        manager = self._classes
        self.classes = manager.classes
        self.class_keystrokes = manager.class_keystrokes
        self.class_descriptions = manager.class_descriptions
        self.class_ids = manager.class_ids
        if manager.class_file_path:
            self.class_file_path = manager.class_file_path
        kept = last_used_after_reload(previous_classes, previous_idx, self.classes)
        self.last_used_class_idx = kept
        manager.last_used_class_idx = kept

    def class_in_use_count(self, name: str) -> int:
        """How many grid labels use this class, including pending moves onto it."""
        from symsorter.ui.class_editor import count_in_use

        cats = getattr(self, "image_categories", None) or {}
        dialog = getattr(self, "_class_editor", None)
        removals = getattr(dialog, "removals", None) if dialog is not None else None
        return count_in_use(cats, name, removals)

    def edit_classes(self):
        """Open the class editor. On Save, move or clear labelled items and reload."""
        from PySide6.QtWidgets import QDialog

        from symsorter.ui.class_editor import ClassEditorDialog, apply_class_removals

        previous_classes = list(self.classes)
        previous_idx = self.last_used_class_idx
        dialog = ClassEditorDialog(self._classes, "grid", self.class_in_use_count, self)
        # remove_class asks class_in_use_count, which has to see this dialog's
        # pending removals while the user is still choosing.
        self._class_editor = dialog
        try:
            accepted = dialog.exec() == QDialog.Accepted
        finally:
            self._class_editor = None
        if not accepted:
            # remove/move replace the manager's lists; point the window at them again.
            self.apply_class_manager(previous_classes, previous_idx)
            self.update_classes_menu()
            self.update_class_info_label()
            return

        def class_id_of(target):
            idx = self._classes.resolve(target)
            if idx is None:
                return None
            return self._classes.get_persistent_id(idx)

        changed = apply_class_removals(
            self.image_categories, dialog.removals, class_id_of
        )
        if dialog.removals and changed:
            self.has_unsaved_changes = True
        redirected = getattr(dialog, "redirected_from", None)
        path = self._classes.class_file_path
        if path:
            self.load_class_file(path)
        self.update_model_with_categories()
        if redirected is not None:
            note_class_file_redirect(self, redirected, self._classes.class_file_path)

    def watch_ambiguous_shortcuts(self):
        """Report an ambiguous shortcut on every grid QAction, including classes."""
        filt = getattr(self, "_ambiguous_shortcut_filter", None)
        if filt is None:
            filt = AmbiguousShortcutFilter(self)
            self._ambiguous_shortcut_filter = filt
        for action in self.findChildren(QAction):
            action.removeEventFilter(filt)
            action.installEventFilter(filt)

    def update_classes_menu(self):
        menu = getattr(self, "classes_menu", None)
        if not menu:
            return
        # remove old class actions (clear shortcuts now; deleteLater is deferred)
        for act in list(menu.actions()):
            if getattr(act, "_is_class_action", False):
                act.setShortcuts([])
                menu.removeAction(act)
                act.deleteLater()

        classes = getattr(self, "classes", None) or []
        if not classes:
            self.watch_ambiguous_shortcuts()
            return

        bound, warnings = class_bindings(self)
        show_binding_warnings(self, warnings)

        if menu.actions():
            sep = menu.addSeparator()
            sep._is_class_action = True

        for idx, name in enumerate(classes):
            keys = bound.get(idx, ())
            text = f"{keys[0]}: {name}" if keys else name
            action = QAction(text, self)
            action._is_class_action = True
            action.setObjectName(str(name))
            if keys:
                # Canonical spelling. Qt accepts "Delete"; only the read path folds "Del".
                action.setShortcuts([QKeySequence(key) for key in keys])
            action.triggered.connect(lambda _=False, i=idx: self.assign_class_to_selected(i))
            menu.addAction(action)
        self.watch_ambiguous_shortcuts()

    def schedule_filter_combo_refresh(self):
        QTimer.singleShot(0, self.update_class_filter_combo)

    def force_update_class_filter_combo(self):
        self.update_class_filter_combo()

    def update_class_filter_combo(self):
        combo = getattr(self, "class_filter_combo", None)
        if not combo:
            return

        combo.blockSignals(True)
        current = combo.currentText()
        combo.clear()
        combo.addItem("All Images")
        combo.addItem("Unallocated")

        # Current class names only. A classifications.json category list still
        # has the name from before a rename, and that is not a class anymore.
        file_classes = []
        for name in getattr(self, "classes", []) or []:
            if name not in file_classes:
                file_classes.append(name)
        for name in sorted(file_classes):
            combo.addItem(name)

        idx = combo.findText(current)
        if idx >= 0:
            combo.setCurrentIndex(idx)
        else:
            combo.setCurrentText("All Images")

        combo.blockSignals(False)

    def apply_class_filter(self, filter_text):
        if not getattr(self, "embeddings", None):
            return

        folder_path = Path(getattr(self, "folder", ""))
        hidden = getattr(self, "hidden_flags", {})
        cats = getattr(self, "image_categories", {})

        if filter_text == "All Images":
            visible = [fn for fn in self.embeddings.keys()
                       if (folder_path / fn).exists() and not hidden.get(fn, False)]
        elif filter_text == "Unallocated":
            visible = [fn for fn in self.embeddings.keys()
                       if (folder_path / fn).exists() and not hidden.get(fn, False) and fn not in cats]
        else:
            manager = getattr(self, "_classes", None)
            visible = [fn for fn in self.embeddings.keys()
                       if (folder_path / fn).exists() and not hidden.get(fn, False)
                       and fn in cats and isinstance(cats[fn], dict)
                       and displayed_class_name(
                           manager, cats[fn].get("class_name", "")
                       ) == filter_text]

        self.image_files = visible
        self.original_order = list(self.image_files)
        if hasattr(self, "rebuild_model_after_filter"):
            self.rebuild_model_after_filter()

    def update_model_with_categories(self):
        """Refresh every tile's tooltip/label from image_categories (after assign or import)."""
        model = getattr(self, "model", None)
        if not model:
            return
        for row in range(model.rowCount()):
            item = model.item(row)
            if not item:
                continue
            fn = item.data(Qt.UserRole)
            if fn:
                self.update_item_with_classification(item, fn)

    def update_item_with_classification(self, item, filename):
        if item.data(FILLER_ROLE):
            item.setText("")
            item.setToolTip("")
            return

        display_name = os.path.basename(filename)
        cats = getattr(self, "image_categories", {})
        show_labels = getattr(self, "show_classification_labels", False)

        if filename in cats:
            info = cats[filename]
            stored = info.get("class_name", "Unknown")
            cname = displayed_class_name(getattr(self, "_classes", None), stored)
            item.setToolTip(
                f"File: {display_name}\nClass: {cname} ({class_id_text(info.get('class_id'))})"
            )
            item.setText(cname if show_labels else "")
        else:
            item.setToolTip(f"File: {display_name}\nClass: Unallocated")
            item.setText("Unallocated" if show_labels else "")

    def show_classified_images(self):
        """Show only images that have a classification, grouped by class."""
        if not getattr(self, "embeddings", None):
            return
        folder_path = Path(getattr(self, "folder", "")) if getattr(self, "folder", "") else None
        hidden = getattr(self, "hidden_flags", {})
        cats = getattr(self, "image_categories", {})

        def exists(fn: str) -> bool:
            return True if not folder_path else (folder_path / fn).exists()

        visible = [
            fn for fn in self.embeddings.keys()
            if exists(fn) and not hidden.get(fn, False) and fn in cats
        ]

        self.image_files = visible
        self.original_order = list(self.image_files)

        # Prefer grouped view
        if hasattr(self, "sort_by_class"):
            self.sort_by_class()
        elif hasattr(self, "rebuild_model_after_filter"):
            self.current_sort_mode = None
            self.rebuild_model_after_filter()