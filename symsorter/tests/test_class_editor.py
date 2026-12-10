"""Class editor: add, rename (alias), refuse a clashing key, remove, reorder.

The dialog is driven headless: slots are called and cells are set directly.
No ``exec()``.
"""
import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QStandardItem
from PySide6.QtWidgets import QApplication, QDialog

from symsorter import keymap
from symsorter.core.class_manager import ClassManager
from symsorter.core.folder_flow import adopt_categories
from symsorter.image_browser import ImageBrowser
from symsorter.ui.class_editor import ClassEditorDialog, apply_class_removals


def _without_time(info):
    """Class identity only. A move also records ``time``."""
    return {key: value for key, value in info.items() if key != "time"}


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
    _set(dialog, 0, "Key", "q")
    before, _ = manager.bindings("grid")
    assert before[0] == ("1", "Q") and before[1] == ("2",)

    dialog.table.setCurrentCell(1, 0)
    dialog.move_up()

    after, warnings = manager.bindings("grid")
    by_name = {name: after[idx] for idx, name in enumerate(manager.classes)}
    assert warnings == []
    assert manager.classes == ["deep", "surface"]
    assert by_name["deep"] == ("1",)
    assert by_name["surface"] == ("2", "Q")
    assert _names(dialog) == ["deep", "surface"]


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
        assert _without_time(window.image_categories["a.jpg"]) == {
            "class_id": 1,
            "class_name": "deep",
        }
        assert _without_time(window.image_categories["b.jpg"]) == {
            "class_id": 1,
            "class_name": "deep",
        }
        assert window.image_categories["c.jpg"]["class_name"] == "deep"
        assert "time" not in window.image_categories["c.jpg"]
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


def _removal_dialog(names, counts):
    manager = ClassManager()
    for name in names:
        manager.add(name)
    dialog = ClassEditorDialog(
        manager, "grid", lambda name: counts.get(name, 0)
    )
    return manager, dialog


def _apply(manager, categories, removals):
    def class_id_of(target):
        idx = manager.resolve(target)
        if idx is None:
            return None
        return manager.get_persistent_id(idx)

    return apply_class_removals(categories, removals, class_id_of)


def test_move_then_clear_clears_items_from_both_classes(qapp, monkeypatch):
    """A→B, then clear B: A's pending move follows B, so both sets are cleared."""
    manager, dialog = _removal_dialog(("surface", "deep"), {"surface": 1, "deep": 1})
    categories = {
        "a.jpg": {"class_id": 0, "class_name": "surface"},
        "b.jpg": {"class_id": 1, "class_name": "deep"},
    }
    answers = iter(["deep", None])
    monkeypatch.setattr(dialog, "_ask_removal", lambda name, count, others: next(answers))

    dialog.table.setCurrentCell(0, 0)
    dialog.remove_class()
    dialog.table.setCurrentCell(0, 0)
    dialog.remove_class()

    assert dialog.removals == {"surface": None, "deep": None}
    assert _apply(manager, categories, dialog.removals) is True
    assert categories == {}


def test_move_then_move_lands_both_classes_on_the_final_target(qapp, monkeypatch):
    """A→B, then B→C: items that were moved to B end on C with A's."""
    manager, dialog = _removal_dialog(
        ("surface", "deep", "kelp"), {"surface": 1, "deep": 1}
    )
    categories = {
        "a.jpg": {"class_id": 0, "class_name": "surface"},
        "b.jpg": {"class_id": 1, "class_name": "deep"},
    }
    answers = iter(["deep", "kelp"])
    monkeypatch.setattr(dialog, "_ask_removal", lambda name, count, others: next(answers))

    dialog.table.setCurrentCell(0, 0)
    dialog.remove_class()
    dialog.table.setCurrentCell(0, 0)
    dialog.remove_class()

    assert dialog.removals == {"surface": "kelp", "deep": "kelp"}
    assert _apply(manager, categories, dialog.removals) is True
    kelp_id = manager.get_persistent_id(manager.classes.index("kelp"))
    assert _without_time(categories["a.jpg"]) == {"class_id": kelp_id, "class_name": "kelp"}
    assert _without_time(categories["b.jpg"]) == {"class_id": kelp_id, "class_name": "kelp"}


def _pending_row_text(dialog):
    assert dialog.table.rowCount() == len(dialog.manager.classes) + 1
    row = dialog.table.rowCount() - 1
    return tuple(
        dialog.table.item(row, col).text() for col in range(dialog.table.columnCount())
    )


def test_pending_add_row_survives_move_and_remove(qapp):
    manager = ClassManager()
    manager.add("surface")
    manager.add("deep")
    dialog = ClassEditorDialog(manager, "grid", lambda name: 0)
    dialog.add_class()
    pending = dialog.table.rowCount() - 1
    _set(dialog, pending, "Key", "q")
    _set(dialog, pending, "Colour", "blue")
    _set(dialog, pending, "Description", "not yet")

    dialog.table.setCurrentCell(1, 0)
    dialog.move_up()
    assert manager.classes == ["deep", "surface"]
    assert _pending_row_text(dialog) == ("", "q", "blue", "not yet")

    dialog.table.setCurrentCell(0, 0)
    dialog.remove_class()
    assert manager.classes == ["surface"]
    assert _pending_row_text(dialog) == ("", "q", "blue", "not yet")
    assert list(manager.class_keystrokes.values()) == []


def test_unsaved_flag_tracks_whether_a_label_changed(qapp, tmp_path, monkeypatch):
    """Save marks the grid dirty only when a removal actually changes a label."""
    path = tmp_path / "classes.yaml"

    def open_grid(categories):
        window = ImageBrowser()
        window._classes.add("surface")
        window._classes.add("deep")
        window._classes.save(path)
        window.load_class_file(path)
        window.image_categories = categories
        window.has_unsaved_changes = False
        return window

    def save_rename(self):
        _set(self, 0, "Name", "seafloor")
        self.save_classes()
        return self.result()

    window = open_grid({"a.jpg": {"class_id": 0, "class_name": "surface"}})
    try:
        monkeypatch.setattr(ClassEditorDialog, "exec", save_rename)
        window.edit_classes()
        assert window.image_categories["a.jpg"]["class_name"] == "surface"
        assert window.has_unsaved_changes is False
    finally:
        _close(window)

    def remove_without_a_matching_label(self):
        self.in_use = lambda name: 1 if name == "surface" else 0
        self.table.setCurrentCell(0, 0)
        self.remove_class()
        self.save_classes()
        return self.result()

    window = open_grid({"a.jpg": {"class_id": 1, "class_name": "deep"}})
    try:
        monkeypatch.setattr(
            ClassEditorDialog, "_ask_removal", lambda self, name, count, others: "deep"
        )
        monkeypatch.setattr(ClassEditorDialog, "exec", remove_without_a_matching_label)
        window.edit_classes()
        assert window.image_categories["a.jpg"]["class_name"] == "deep"
        assert window.has_unsaved_changes is False
    finally:
        _close(window)

    def move_surface(self):
        self.table.setCurrentCell(0, 0)
        self.remove_class()
        self.save_classes()
        return self.result()

    window = open_grid(
        {
            "a.jpg": {"class_id": 0, "class_name": "surface"},
            "b.jpg": {"class_id": 0, "class_name": "surface"},
        }
    )
    try:
        monkeypatch.setattr(ClassEditorDialog, "exec", move_surface)
        window.edit_classes()
        assert window.image_categories["a.jpg"]["class_name"] == "deep"
        assert window.image_categories["b.jpg"]["class_name"] == "deep"
        assert window.has_unsaved_changes is True
    finally:
        _close(window)


def test_save_oserror_keeps_the_dialog_open_and_skips_removals(qapp, tmp_path, monkeypatch):
    path = tmp_path / "classes.yaml"
    window = ImageBrowser()
    held = {}
    try:
        window._classes.add("surface")
        window._classes.add("deep")
        window._classes.save(path)
        window.load_class_file(path)
        window.image_categories = {
            "a.jpg": {"class_id": 0, "class_name": "surface"},
        }
        window.has_unsaved_changes = False

        def edit(self):
            def boom(save_path):
                raise OSError("read-only file system")

            self.manager.save = boom
            self.table.setCurrentCell(0, 0)
            self.remove_class()
            self.save_classes()
            held["result"] = self.result()
            held["message"] = self.clash_label.text()
            return self.result()

        monkeypatch.setattr(
            ClassEditorDialog, "_ask_removal", lambda self, name, count, others: "deep"
        )
        monkeypatch.setattr(ClassEditorDialog, "exec", edit)
        window.edit_classes()

        assert held["result"] != QDialog.Accepted
        assert held["message"] == "read-only file system"
        assert window.image_categories["a.jpg"] == {
            "class_id": 0,
            "class_name": "surface",
        }
        assert window.has_unsaved_changes is False
        saved = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert [row["name"] for row in saved["classes"]] == ["surface", "deep"]
    finally:
        _close(window)


def _filter_class_names(window):
    skip = {"All Images", "Unallocated"}
    combo = window.class_filter_combo
    return [combo.itemText(i) for i in range(combo.count()) if combo.itemText(i) not in skip]


def test_grid_rename_shows_alias_labels_as_the_new_class(qapp, tmp_path, monkeypatch):
    """Labels stay on the old name. The grid, filter, and menu show the new one."""
    path = tmp_path / "classes.yaml"
    for name in ("a.jpg", "b.jpg"):
        Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(tmp_path / name)

    window = ImageBrowser()
    try:
        window._classes.add("turtle_deep")
        window._classes.save(path)
        window.load_class_file(path)
        window.folder = str(tmp_path)
        window.embeddings = {
            "a.jpg": np.ones(4, dtype=np.float32),
            "b.jpg": np.ones(4, dtype=np.float32),
        }
        window.image_files = ["a.jpg", "b.jpg"]
        window.image_categories = {
            "a.jpg": {"class_id": 0, "class_name": "turtle_deep"},
            "b.jpg": {"class_id": 0, "class_name": "turtle_deep"},
        }
        window.show_classification_labels = True
        for filename in window.image_files:
            item = QStandardItem()
            item.setData(filename, Qt.UserRole)
            window.model.appendRow(item)
        window.update_model_with_categories()
        assert window.model.item(0).text() == "turtle_deep"

        def edit(self):
            _set(self, 0, "Name", "deep")
            self.save_classes()
            return self.result()

        monkeypatch.setattr(ClassEditorDialog, "exec", edit)
        window.edit_classes()

        assert window.image_categories["a.jpg"]["class_name"] == "turtle_deep"
        assert window.image_categories["b.jpg"]["class_name"] == "turtle_deep"
        assert window._classes.classes == ["deep"]
        assert window._classes.resolve("turtle_deep") == window.classes.index("deep")
        assert window.model.item(0).text() == "deep"
        assert window.model.item(1).text() == "deep"
        assert "Class: deep" in window.model.item(0).toolTip()
        assert "turtle_deep" not in window.model.item(0).toolTip()
        assert "Class: deep" in window.model.item(1).toolTip()
        assert _class_action_texts(window) == ["1: deep"]

        QApplication.processEvents()
        assert _filter_class_names(window) == ["deep"]

        window.apply_class_filter("deep")
        assert window.image_files == ["a.jpg", "b.jpg"]
    finally:
        _close(window)


def _window_with_two_surface_labels(tmp_path):
    """Surface (A) has two labels. Deep (B) and kelp (C) have none."""
    path = tmp_path / "classes.yaml"
    window = ImageBrowser()
    window._classes.add("surface")
    window._classes.add("deep")
    window._classes.add("kelp")
    window._classes.save(path)
    window.load_class_file(path)
    surface_id = window.class_ids[window.classes.index("surface")]
    window.image_categories = {
        "a.jpg": {"class_id": surface_id, "class_name": "surface"},
        "b.jpg": {"class_id": surface_id, "class_name": "surface"},
    }
    window.has_unsaved_changes = False
    return window


def _move_surface_onto_deep_then_remove_deep(monkeypatch, window, second_choice):
    prompts = []

    def ask(self, name, count, others):
        prompts.append((name, count, list(others)))
        if name == "surface":
            return "deep"
        return second_choice

    def edit(self):
        self.table.setCurrentCell(0, 0)
        self.remove_class()
        self.table.setCurrentCell(0, 0)
        self.remove_class()
        self.save_classes()
        return self.result()

    monkeypatch.setattr(ClassEditorDialog, "_ask_removal", ask)
    monkeypatch.setattr(ClassEditorDialog, "exec", edit)
    window.edit_classes()
    return prompts


def test_move_onto_empty_class_then_clear_prompts_for_pending_items(
    qapp, tmp_path, monkeypatch
):
    """Move A→B when B has no labels, then remove B and clear.

    The prompt shows A's 2 items. Clear leaves them with no label.
    """
    window = _window_with_two_surface_labels(tmp_path)
    try:
        prompts = _move_surface_onto_deep_then_remove_deep(monkeypatch, window, None)
        assert prompts == [
            ("surface", 2, ["deep", "kelp"]),
            ("deep", 2, ["kelp"]),
        ]
        assert "a.jpg" not in window.image_categories
        assert "b.jpg" not in window.image_categories
    finally:
        _close(window)


def test_move_onto_empty_class_then_choose_another_class(
    qapp, tmp_path, monkeypatch
):
    """Move A→B when B has no labels, then remove B and choose C. Both items end on C."""
    window = _window_with_two_surface_labels(tmp_path)
    try:
        prompts = _move_surface_onto_deep_then_remove_deep(monkeypatch, window, "kelp")
        assert prompts == [
            ("surface", 2, ["deep", "kelp"]),
            ("deep", 2, ["kelp"]),
        ]
        kelp_id = window.class_ids[window.classes.index("kelp")]
        assert _without_time(window.image_categories["a.jpg"]) == {
            "class_id": kelp_id,
            "class_name": "kelp",
        }
        assert _without_time(window.image_categories["b.jpg"]) == {
            "class_id": kelp_id,
            "class_name": "kelp",
        }
    finally:
        _close(window)


def test_apply_class_removals_never_leaves_a_missing_class_name():
    """A target that is not a current class or alias is not written onto an item.

    Surface's two items are still labelled surface, and the pending move still
    says surface → deep, but both classes are already gone. Those labels are
    dropped. Kelp is an alias of weed and is also pointed at deep; the alias
    still resolves, so that label is left as kelp instead of being cleared or
    rewritten to deep.
    """
    manager = ClassManager()
    manager.add("surface")
    manager.add("deep")
    manager.add("kelp")
    kelp_id = manager.get_persistent_id(manager.classes.index("kelp"))
    manager.rename(manager.classes.index("kelp"), "weed")
    surface_id = manager.get_persistent_id(manager.classes.index("surface"))
    categories = {
        "a.jpg": {"class_id": surface_id, "class_name": "surface"},
        "b.jpg": {"class_id": surface_id, "class_name": "surface"},
        "c.jpg": {"class_id": kelp_id, "class_name": "kelp"},
    }
    manager.remove(manager.classes.index("surface"))
    manager.remove(manager.classes.index("deep"))
    assert manager.classes == ["weed"]
    assert manager.resolve("kelp") == 0

    _apply(manager, categories, {"surface": "deep", "kelp": "deep"})

    for info in categories.values():
        assert manager.resolve(info["class_name"]) is not None, info
    assert "a.jpg" not in categories
    assert "b.jpg" not in categories
    assert categories["c.jpg"] == {"class_id": kelp_id, "class_name": "kelp"}


def test_text_class_file_saves_sibling_yaml(qapp, tmp_path, monkeypatch):
    """A .txt class file is left untouched; the edit is written to <stem>.yaml."""
    original = b"turtle\ndugong\n"
    path = tmp_path / "classes.txt"
    path.write_bytes(original)
    window = ImageBrowser()
    try:
        window.load_class_file(path)
        assert window.classes == ["turtle", "dugong"]

        def edit(self):
            self.add_class()
            _set(self, self.table.rowCount() - 1, "Name", "kelp")
            self.save_classes()
            return self.result()

        monkeypatch.setattr(ClassEditorDialog, "exec", edit)
        window.edit_classes()

        assert path.read_bytes() == original
        yaml_path = tmp_path / "classes.yaml"
        loaded = ClassManager()
        assert loaded.load(yaml_path)
        assert loaded.classes == ["turtle", "dugong", "kelp"]
        assert Path(window.class_file_path) == yaml_path
        assert window.statusBar().currentMessage() == (
            "Saved classes to classes.yaml; left classes.txt unchanged"
        )
        assert _class_action_texts(window) == ["1: turtle", "2: dugong", "3: kelp"]
    finally:
        _close(window)


def test_filter_combo_drops_old_name_after_rename(qapp, tmp_path, monkeypatch):
    """Save rebuilds the filter from current class names, not the JSON categories."""
    path = tmp_path / "classes.yaml"
    (tmp_path / "classifications.json").write_text(
        json.dumps({"categories": [{"id": 0, "name": "turtle_deep"}]}),
        encoding="utf-8",
    )
    window = ImageBrowser()
    try:
        window._classes.add("turtle_deep")
        window._classes.save(path)
        window.folder = str(tmp_path)
        window.load_class_file(path)

        def edit(self):
            _set(self, 0, "Name", "deep")
            self.save_classes()
            return self.result()

        monkeypatch.setattr(ClassEditorDialog, "exec", edit)
        window.edit_classes()
        QApplication.processEvents()
        assert _filter_class_names(window) == ["deep"]
    finally:
        _close(window)
