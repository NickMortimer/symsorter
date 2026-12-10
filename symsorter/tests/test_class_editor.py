"""Class editor: add, rename (alias), refuse a clashing key, remove, reorder.

The dialog is driven headless: slots are called and cells are set directly.
No ``exec()``.
"""
from pathlib import Path

import yaml
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QDialog

from symsorter import keymap
from symsorter.core.class_manager import ClassManager
from symsorter.core.folder_flow import adopt_categories
from symsorter.image_browser import ImageBrowser
from symsorter.ui.class_editor import ClassEditorDialog


def _column(dialog, header):
    for col in range(dialog.table.columnCount()):
        item = dialog.table.horizontalHeaderItem(col)
        if item is not None and item.text() == header:
            return col
    raise AssertionError(f"no {header!r} column")


def _set(dialog, row, header, text):
    dialog.table.item(row, _column(dialog, header)).setText(text)


def _names(dialog):
    col = _column(dialog, "Name")
    return [dialog.table.item(row, col).text() for row in range(dialog.table.rowCount())]


def _class_action_texts(window):
    return [
        action.text()
        for action in window.classes_menu.actions()
        if getattr(action, "_is_class_action", False) and not action.isSeparator()
    ]


def _close(window):
    window.has_unsaved_changes = False
    window.close()


def test_add_and_save_round_trip(qapp, tmp_path):
    path = tmp_path / "classes.yaml"
    manager = ClassManager(path)
    manager.add("surface", description="top")
    manager.save(path)

    dialog = ClassEditorDialog(manager, "grid", lambda name: 0)
    dialog.add_class()
    row = dialog.table.rowCount() - 1
    _set(dialog, row, "Name", "deep")
    _set(dialog, row, "Key", "q")
    _set(dialog, row, "Colour", "blue")
    _set(dialog, row, "Description", "below the surface")
    dialog.save_classes()

    assert dialog.result() == QDialog.Accepted
    loaded = ClassManager()
    assert loaded.load(path)
    assert loaded.classes == ["surface", "deep"]
    assert loaded.class_descriptions[0] == "top"
    assert loaded.class_keystrokes[1] == "q"
    assert loaded.colours[1] == "blue"
    assert loaded.class_descriptions[1] == "below the surface"
    keys, warnings = loaded.bindings("grid")
    assert warnings == []
    assert keys[1] == ("2", "Q")


def test_rename_adds_alias(qapp, tmp_path):
    path = tmp_path / "classes.yaml"
    manager = ClassManager(path)
    manager.add("surface")
    manager.save(path)
    original_id = manager.class_ids[0]

    dialog = ClassEditorDialog(manager, "grid", lambda name: 0)
    _set(dialog, 0, "Name", "seafloor")
    dialog.save_classes()

    loaded = ClassManager()
    assert loaded.load(path)
    assert loaded.classes == ["seafloor"]
    assert loaded.class_ids[0] == original_id
    assert loaded.aliases[0] == ["surface"]
    assert loaded.resolve("surface") == 0


def test_clashing_key_refused(qapp):
    """``p`` on the grid is the SAM point tool. The cell is refused with Task 2's text."""
    manager = ClassManager()
    manager.add("plastic")
    dialog = ClassEditorDialog(manager, "grid", lambda name: 0)
    _set(dialog, 0, "Key", "p")

    assert manager.class_keystrokes.get(0, "") == ""
    assert dialog.table.item(0, _column(dialog, "Key")).text() == ""
    assert dialog.clash_label.text() == "plastic: key P clashes with prompt_point"


def test_remove_unused_does_not_ask(qapp, monkeypatch):
    manager = ClassManager()
    manager.add("surface")
    manager.add("deep")
    dialog = ClassEditorDialog(manager, "grid", lambda name: 0)
    dialog.table.setCurrentCell(0, 0)

    def ask(name, count, others):
        raise AssertionError("unused class should be removed without asking")

    monkeypatch.setattr(dialog, "_ask_removal", ask)
    dialog.remove_class()
    assert dialog.removals == {}
    assert manager.classes == ["deep"]
    assert _names(dialog) == ["deep"]


def test_close_without_save_restores_the_manager(qapp, tmp_path):
    path = tmp_path / "classes.yaml"
    manager = ClassManager(path)
    manager.add("surface")
    manager.save(path)
    dialog = ClassEditorDialog(manager, "grid", lambda name: 0)
    dialog.add_class()
    _set(dialog, dialog.table.rowCount() - 1, "Name", "deep")
    assert manager.classes == ["surface", "deep"]
    dialog.reject()
    assert manager.classes == ["surface"]
    loaded = ClassManager()
    assert loaded.load(path)
    assert loaded.classes == ["surface"]


def test_remove_renamed_class_counts_items_still_under_the_alias(qapp, monkeypatch):
    """A rename leaves grid labels on the old name. Removing the class still sees them."""
    manager = ClassManager()
    manager.add("surface")
    manager.add("deep")
    dialog = ClassEditorDialog(
        manager, "grid", lambda name: 3 if name == "surface" else 0
    )
    _set(dialog, 0, "Name", "seafloor")
    dialog.table.setCurrentCell(0, 0)
    seen = {}

    def ask(name, count, others):
        seen["name"] = name
        seen["count"] = count
        seen["others"] = list(others)
        return "deep"

    monkeypatch.setattr(dialog, "_ask_removal", ask)
    dialog.remove_class()

    assert seen == {"name": "seafloor", "count": 3, "others": ["deep"]}
    assert dialog.removals == {"surface": "deep"}
    assert manager.classes == ["deep"]


def test_remove_in_use_records_move_target(qapp, monkeypatch):
    manager = ClassManager()
    manager.add("surface")
    manager.add("deep")
    manager.add("kelp")
    dialog = ClassEditorDialog(
        manager, "grid", lambda name: 4 if name == "surface" else 0
    )
    dialog.table.setCurrentCell(0, 0)
    seen = {}

    def ask(name, count, others):
        seen["name"] = name
        seen["count"] = count
        seen["others"] = list(others)
        return "kelp"

    monkeypatch.setattr(dialog, "_ask_removal", ask)
    dialog.remove_class()

    assert seen == {"name": "surface", "count": 4, "others": ["deep", "kelp"]}
    assert dialog.removals == {"surface": "kelp"}
    assert manager.classes == ["deep", "kelp"]
    assert _names(dialog) == ["deep", "kelp"]


def test_reorder_changes_number_keys(qapp):
    manager = ClassManager()
    manager.add("surface")
    manager.add("deep")
    dialog = ClassEditorDialog(manager, "grid", lambda name: 0)
    before, _ = manager.bindings("grid")
    assert before[0] == ("1",) and before[1] == ("2",)

    dialog.table.setCurrentCell(0, 0)
    dialog.move_down()

    after, warnings = manager.bindings("grid")
    assert warnings == []
    assert manager.classes == ["deep", "surface"]
    assert after[0] == ("1",) and after[1] == ("2",)
    assert _names(dialog) == ["deep", "surface"]
    assert manager.classes[0] == "deep"


def test_classes_menu_edits_classes_without_a_shortcut(qapp, monkeypatch):
    binding = next(b for b in keymap.SCREENS["grid"] if b.action == "edit_classes")
    assert binding == keymap.Binding("edit_classes", (), "Edit classes…", menu=True)

    window = ImageBrowser()
    opened = []

    def fake_exec(self):
        opened.append(self)
        return QDialog.Rejected

    monkeypatch.setattr(ClassEditorDialog, "exec", fake_exec)
    try:
        action = window.findChild(QAction, "edit_classes")
        assert action is not None
        assert action.text().replace("&", "") == "Edit Classes…"
        assert list(action.shortcuts()) == []
        action.trigger()
        assert len(opened) == 1
        assert opened[0].manager is window._classes
        assert opened[0].screen == "grid"
        assert opened[0].in_use == window.class_in_use_count
    finally:
        _close(window)


def test_grid_save_moves_categories_and_reloads(qapp, tmp_path, monkeypatch):
    path = tmp_path / "classes.yaml"
    window = ImageBrowser()
    try:
        window._classes.add("surface")
        window._classes.add("deep")
        window._classes.save(path)
        window.load_class_file(path)
        assert _class_action_texts(window) == ["1: surface", "2: deep"]
        window.image_categories = {
            "a.jpg": {"class_id": 0, "class_name": "surface"},
            "b.jpg": {"class_id": 0, "class_name": "surface"},
            "c.jpg": {"class_id": 1, "class_name": "deep"},
        }
        window.has_unsaved_changes = False

        def ask(self, name, count, others):
            assert name == "surface" and count == 2 and list(others) == ["deep"]
            return "deep"

        def edit(self):
            self.table.setCurrentCell(0, 0)
            self.remove_class()
            self.save_classes()
            return self.result()

        monkeypatch.setattr(ClassEditorDialog, "_ask_removal", ask)
        monkeypatch.setattr(ClassEditorDialog, "exec", edit)
        window.edit_classes()

        deep_id = window.class_ids[window.classes.index("deep")]
        assert deep_id == 1
        assert window.image_categories["a.jpg"] == {"class_id": 1, "class_name": "deep"}
        assert window.image_categories["b.jpg"] == {"class_id": 1, "class_name": "deep"}
        assert window.image_categories["c.jpg"]["class_name"] == "deep"
        assert window.has_unsaved_changes is True
        assert window.classes == ["deep"]
        assert _class_action_texts(window) == ["1: deep"]
        assert Path(window.class_file_path) == path
    finally:
        _close(window)


def test_grid_save_clears_categories(qapp, tmp_path, monkeypatch):
    path = tmp_path / "classes.yaml"
    window = ImageBrowser()
    try:
        window._classes.add("surface")
        window._classes.add("deep")
        window._classes.save(path)
        window.load_class_file(path)
        window.image_categories = {
            "a.jpg": {"class_id": 0, "class_name": "surface"},
            "c.jpg": {"class_id": 1, "class_name": "deep"},
        }
        window.has_unsaved_changes = False
        seen = {}

        def ask(self, name, count, others):
            return None

        def edit(self):
            self.table.setCurrentCell(0, 0)
            self.remove_class()
            seen["removals"] = dict(self.removals)
            self.save_classes()
            return self.result()

        monkeypatch.setattr(ClassEditorDialog, "_ask_removal", ask)
        monkeypatch.setattr(ClassEditorDialog, "exec", edit)
        window.edit_classes()
        assert seen["removals"] == {"surface": None}

        assert "a.jpg" not in window.image_categories
        assert window.image_categories["c.jpg"]["class_name"] == "deep"
        assert window.has_unsaved_changes is True
        assert window.classes == ["deep"]
    finally:
        _close(window)


def test_save_without_class_file_asks_for_a_path(qapp, tmp_path, monkeypatch):
    dest = tmp_path / "classes.yaml"
    window = ImageBrowser()
    try:
        adopt_categories(
            window._classes,
            [{"id": 3, "name": "surface"}, {"id": 4, "name": "deep"}],
        )
        window.apply_class_manager([], None)
        assert window._classes.class_file_path is None

        seen = {}

        def edit(self):
            self.save_classes()
            seen["result"] = self.result()
            return self.result()

        monkeypatch.setattr(ClassEditorDialog, "_ask_save_path", lambda self: str(dest))
        monkeypatch.setattr(ClassEditorDialog, "exec", edit)
        window.edit_classes()

        assert dest.exists()
        saved = yaml.safe_load(dest.read_text(encoding="utf-8"))
        assert [row["name"] for row in saved["classes"]] == ["surface", "deep"]
        assert [row["class_id"] for row in saved["classes"]] == [3, 4]
        assert Path(window.class_file_path) == dest
        assert window.classes == ["surface", "deep"]
        assert window.class_ids == {0: 3, 1: 4}
        assert seen["result"] == QDialog.Accepted
    finally:
        _close(window)
