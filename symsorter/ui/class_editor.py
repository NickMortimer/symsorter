"""Edit classes: name, own key, colour, and description.

The dialog writes the ``ClassManager`` it is given as the user edits, and
``save_classes`` writes that manager to its class file. ``reject`` puts the
manager back, so closing without Save leaves it unchanged. A clashing own
key is refused with the warning ``ClassManager.bindings`` already builds.
"""
from pathlib import Path

from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

import symsorter.reviewer as reviewer_mod
from symsorter.core.class_manager import ClassManager

COL_NAME = 0
COL_KEY = 1
COL_COLOUR = 2
COL_DESCRIPTION = 3
_HEADERS = ("Name", "Key", "Colour", "Description")
_CLEAR = "(clear)"


def clone_state(manager: ClassManager) -> dict:
    return {
        "classes": list(manager.classes),
        "class_keystrokes": dict(manager.class_keystrokes),
        "class_descriptions": dict(manager.class_descriptions),
        "class_ids": dict(manager.class_ids),
        "id_to_index": dict(manager.id_to_index),
        "aliases": {idx: list(names) for idx, names in manager.aliases.items()},
        "colours": dict(manager.colours),
        "class_file_path": manager.class_file_path,
        "last_used_class_idx": manager.last_used_class_idx,
    }


def restore_state(manager: ClassManager, state: dict) -> None:
    """Copy ``state`` onto ``manager`` without replacing its containers.

    The grid holds the same lists and dicts. Replacing them would leave the
    window looking at the copies from before the edit.
    """
    manager.classes[:] = state["classes"]
    _replace(manager.class_keystrokes, state["class_keystrokes"])
    _replace(manager.class_descriptions, state["class_descriptions"])
    _replace(manager.class_ids, state["class_ids"])
    _replace(manager.id_to_index, state["id_to_index"])
    manager.aliases.clear()
    for idx, names in state["aliases"].items():
        manager.aliases[idx] = list(names)
    _replace(manager.colours, state["colours"])
    manager.class_file_path = state["class_file_path"]
    manager.last_used_class_idx = state["last_used_class_idx"]


def manager_copy(manager: ClassManager) -> ClassManager:
    trial = ClassManager()
    restore_state(trial, clone_state(manager))
    return trial


def key_warning(manager: ClassManager, screen: str, idx: int, keystroke: str) -> str | None:
    """Clash text from ``ClassManager.bindings`` for this class's own key.

    ``None`` when the key is empty or free. The text is the Task 2 warning,
    not a second checker.
    """
    trial = manager_copy(manager)
    raw = keystroke.strip()
    if raw:
        trial.class_keystrokes[idx] = raw
    else:
        trial.class_keystrokes.pop(idx, None)
    name = trial.classes[idx]
    _bound, warnings = trial.bindings(screen)
    prefix = f"{name}: key "
    for warning in warnings:
        if warning.startswith(prefix):
            return warning
    return None


def count_in_use(categories, name, removals) -> int:
    """Labels stored as ``name``, plus labels a pending removal moves onto it.

    The removal key is the stored class. ``remove_class`` records the current
    name and each alias that has labels as its own key. The class is already
    gone when a later removal asks, so the stored name is the source.
    """
    if not categories:
        return 0
    removals = removals or {}
    total = 0
    for info in categories.values():
        if not isinstance(info, dict):
            continue
        label = info.get("class_name")
        if label == name or (label in removals and removals[label] == name):
            total += 1
    return total


def apply_class_removals(categories: dict, removals: dict, class_id_of) -> bool:
    """Move or clear labelled items. ``None`` deletes the entry.

    One pass over the labels as they are now. ``ClassEditorDialog`` points an
    earlier removal at the later choice before this runs, so each stored name
    already maps at the final target. A target that is not a current class or
    alias is not written. When the stored name is not one either, the label is
    dropped, so a deleted class name is never what remains. Returns whether
    any entry changed.
    """
    if not removals or not categories:
        return False
    planned = []
    for filename, info in categories.items():
        if isinstance(info, dict) and info.get("class_name") in removals:
            planned.append((filename, removals[info["class_name"]]))
    changed = False
    for filename, target in planned:
        if target is None:
            if categories.pop(filename, None) is not None:
                changed = True
            continue
        info = categories.get(filename)
        if not isinstance(info, dict):
            continue
        class_id = class_id_of(target)
        if class_id is None:
            if class_id_of(info.get("class_name")) is None:
                if categories.pop(filename, None) is not None:
                    changed = True
            continue
        name_changed = info.get("class_name") != target
        id_changed = info.get("class_id") != class_id
        if not name_changed and not id_changed:
            continue
        info["class_name"] = target
        info["class_id"] = class_id
        info["time"] = reviewer_mod.utc_now_z()
        changed = True
    return changed


class ClassEditorDialog(QDialog):
    def __init__(self, manager: ClassManager, screen: str, in_use, parent=None):
        super().__init__(parent)
        self.manager = manager
        self.screen = screen
        self.in_use = in_use
        self.removals: dict[str, str | None] = {}
        self.redirected_from = None
        self._snapshot = clone_state(manager)
        self._filling = False

        self.setWindowTitle("Edit Classes")
        self.resize(680, 420)

        self.table = QTableWidget(0, len(_HEADERS), self)
        self.table.setHorizontalHeaderLabels(list(_HEADERS))
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.itemChanged.connect(self._on_item_changed)

        self.clash_label = QLabel("")
        self.clash_label.setWordWrap(True)
        self.clash_label.setObjectName("clashLabel")

        add_button = QPushButton("Add")
        remove_button = QPushButton("Remove")
        up_button = QPushButton("Up")
        down_button = QPushButton("Down")
        save_button = QPushButton("Save")
        save_button.setDefault(True)
        add_button.clicked.connect(self.add_class)
        remove_button.clicked.connect(self.remove_class)
        up_button.clicked.connect(self.move_up)
        down_button.clicked.connect(self.move_down)
        save_button.clicked.connect(self.save_classes)

        buttons = QHBoxLayout()
        buttons.addWidget(add_button)
        buttons.addWidget(remove_button)
        buttons.addWidget(up_button)
        buttons.addWidget(down_button)
        buttons.addStretch(1)
        buttons.addWidget(save_button)

        layout = QVBoxLayout(self)
        layout.addWidget(self.table)
        layout.addWidget(self.clash_label)
        layout.addLayout(buttons)

        self._fill_table()

    def reject(self):
        if self.result() != QDialog.Accepted:
            restore_state(self.manager, self._snapshot)
            self.removals.clear()
        super().reject()

    def add_class(self):
        if self.table.rowCount() > len(self.manager.classes):
            self.table.setCurrentCell(self.table.rowCount() - 1, COL_NAME)
            return
        row = self.table.rowCount()
        self._filling = True
        self.table.blockSignals(True)
        try:
            self.table.insertRow(row)
            for col in range(len(_HEADERS)):
                self.table.setItem(row, col, QTableWidgetItem(""))
        finally:
            self.table.blockSignals(False)
            self._filling = False
        self.table.setCurrentCell(row, COL_NAME)

    def remove_class(self):
        row = self.table.currentRow()
        if row < 0:
            return
        if row >= len(self.manager.classes):
            self.table.removeRow(row)
            return
        pending = self._pending_values()
        name = self.manager.classes[row]
        # Labels stay on the old name after a rename, so count every alias too.
        used = []
        for candidate in (name, *self.manager.aliases.get(row, ())):
            count = int(self.in_use(candidate))
            if count:
                used.append((candidate, count))
        if used:
            others = [other for i, other in enumerate(self.manager.classes) if i != row]
            total = sum(count for _used_name, count in used)
            choice = self._ask_removal(name, total, others)
            if choice is False:
                return
            # An earlier move onto this class follows this choice. A later
            # clear stores None, so those items are cleared too.
            self._repoint_removals(row, choice)
            for used_name, _count in used:
                self.removals[used_name] = choice
        self.manager.remove(row)
        self._fill_table(pending)
        if self.manager.classes:
            self.table.setCurrentCell(min(row, len(self.manager.classes) - 1), COL_NAME)

    def move_up(self):
        self._move(-1)

    def move_down(self):
        self._move(1)

    def save_classes(self):
        path = self.manager.class_file_path
        if not path:
            chosen = self._ask_save_path()
            if not chosen:
                return
            path = chosen
        path = Path(path)
        try:
            written = Path(self.manager.save(path))
        except OSError as exc:
            self.clash_label.setText(str(exc))
            return
        self.manager.class_file_path = written
        self.redirected_from = path if written != path else None
        self.accept()

    def _ask_save_path(self) -> str:
        path, _selected = QFileDialog.getSaveFileName(
            self,
            "Save Class File",
            "",
            "YAML files (*.yaml *.yml);;All files (*)",
        )
        return path

    def _ask_removal(self, name: str, count: int, others: list[str]):
        """Target class name, ``None`` to clear, or ``False`` if cancelled."""
        choices = list(others) + [_CLEAR]
        label = f"{name}: Move its {count} items to another class, or clear them?"
        choice, ok = QInputDialog.getItem(
            self,
            "Remove class",
            label,
            choices,
            0,
            False,
        )
        if not ok:
            return False
        if choice == _CLEAR:
            return None
        return choice

    def _move(self, delta: int):
        row = self.table.currentRow()
        if row < 0 or row >= len(self.manager.classes):
            return
        target = row + delta
        if target < 0 or target >= len(self.manager.classes):
            return
        pending = self._pending_values()
        self.manager.move(row, target)
        self._fill_table(pending)
        self.table.setCurrentCell(target, COL_NAME)

    def _pending_values(self):
        """Cells of the unnamed Add row, or ``None`` when there isn't one.

        The row is not in the manager until it has a name, so a rebuild has
        to copy it across itself.
        """
        count = len(self.manager.classes)
        if self.table.rowCount() != count + 1:
            return None
        row = count
        values = []
        for col in range(len(_HEADERS)):
            item = self.table.item(row, col)
            values.append(item.text() if item is not None else "")
        return values

    def _repoint_removals(self, row: int, choice):
        """Send earlier moves that landed on this class to ``choice``."""
        names = {self.manager.classes[row], *self.manager.aliases.get(row, ())}
        for old, target in list(self.removals.items()):
            if target in names:
                self.removals[old] = choice

    def _fill_table(self, pending=None):
        self._filling = True
        self.table.blockSignals(True)
        try:
            self.table.setRowCount(0)
            for idx, name in enumerate(self.manager.classes):
                self.table.insertRow(idx)
                values = (
                    name,
                    self.manager.class_keystrokes.get(idx, ""),
                    self.manager.colours.get(idx, ""),
                    self.manager.class_descriptions.get(idx, ""),
                )
                for col, text in enumerate(values):
                    self.table.setItem(idx, col, QTableWidgetItem(text))
            if pending is not None:
                row = self.table.rowCount()
                self.table.insertRow(row)
                for col, text in enumerate(pending):
                    self.table.setItem(row, col, QTableWidgetItem(text))
        finally:
            self.table.blockSignals(False)
            self._filling = False

    def _on_item_changed(self, item):
        if self._filling:
            return
        row = item.row()
        col = item.column()
        text = item.text()
        if row >= len(self.manager.classes):
            if col == COL_NAME:
                self._commit_pending_name(row, text)
            return
        if col == COL_NAME:
            self._rename(row, text)
        elif col == COL_KEY:
            self._set_key(row, text)
        elif col == COL_COLOUR:
            _set_optional(self.manager.colours, row, text)
        elif col == COL_DESCRIPTION:
            _set_optional(self.manager.class_descriptions, row, text)

    def _commit_pending_name(self, row, text):
        name = text.strip()
        if not name:
            return
        colour = self.table.item(row, COL_COLOUR).text()
        description = self.table.item(row, COL_DESCRIPTION).text()
        try:
            self.manager.add(name, colour=colour, description=description)
        except ValueError as exc:
            self._set_cell(row, COL_NAME, "")
            self.clash_label.setText(str(exc))
            return
        key = self.table.item(row, COL_KEY).text()
        if key.strip():
            self._set_key(row, key)
        else:
            self.clash_label.clear()

    def _rename(self, row, text):
        new = text.strip()
        old = self.manager.classes[row]
        if new == old:
            return
        try:
            self.manager.rename(row, new)
        except ValueError as exc:
            self._set_cell(row, COL_NAME, old)
            self.clash_label.setText(str(exc))
            return
        self.clash_label.clear()

    def _set_key(self, row, text):
        warning = key_warning(self.manager, self.screen, row, text)
        if warning:
            self._set_cell(row, COL_KEY, self.manager.class_keystrokes.get(row, ""))
            self.clash_label.setText(warning)
            return
        self.clash_label.clear()
        raw = text.strip()
        if raw:
            self.manager.class_keystrokes[row] = raw
        else:
            self.manager.class_keystrokes.pop(row, None)

    def _set_cell(self, row, col, text):
        self._filling = True
        self.table.blockSignals(True)
        try:
            self.table.item(row, col).setText(text)
        finally:
            self.table.blockSignals(False)
            self._filling = False


def _replace(dest: dict, src: dict) -> None:
    dest.clear()
    dest.update(src)


def _set_optional(mapping: dict, idx: int, text: str) -> None:
    raw = text.strip()
    if raw:
        mapping[idx] = raw
    else:
        mapping.pop(idx, None)
