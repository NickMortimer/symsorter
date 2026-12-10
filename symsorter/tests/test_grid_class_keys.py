"""Grid class shortcuts come from ClassManager.bindings, not from raw keystrokes."""
import json

import numpy as np
import yaml
from PIL import Image
from PySide6.QtCore import QItemSelectionModel, Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from symsorter import keymap
from symsorter.clip_encode import save_folder_embeddings
from symsorter.image_browser import ImageBrowser


def _folder(tmp_path):
    """Three synthetic JPEGs plus an embeddings npz."""
    files = []
    embeddings = {}
    dimensions = {}
    for i in range(3):
        name = f"f{i}.jpg"
        Image.fromarray(np.full((16, 16, 3), 30 + i * 40, np.uint8)).save(tmp_path / name)
        files.append(name)
        embeddings[name] = np.ones(4, dtype=np.float32) * (i + 1)
        dimensions[name] = (16, 16)
    npz = tmp_path / "embeddings.npz"
    save_folder_embeddings(npz, embeddings, dimensions_dict=dimensions, crop_size=224)
    return npz, files


def _write_classes(path, entries):
    path.write_text(
        yaml.safe_dump({"classes": entries}, sort_keys=False),
        encoding="utf-8",
    )


def _actions_for_key(window, key):
    want = keymap.normalise_key(key)
    found = []
    for action in window.findChildren(QAction):
        for shortcut in action.shortcuts():
            text = shortcut.toString(QKeySequence.PortableText)
            if not text:
                continue
            try:
                got = keymap.normalise_key(text)
            except ValueError:
                got = text
            if got == want:
                found.append(action)
                break
    return found


def _action_bound_to(window, key):
    found = _actions_for_key(window, key)
    names = [action.objectName() or action.text() for action in found]
    assert len(found) == 1, f"expected one action for {key}, got {names}"
    return found[0]


def _class_action_texts(window):
    menu = window.classes_menu
    return [
        action.text()
        for action in menu.actions()
        if getattr(action, "_is_class_action", False) and not action.isSeparator()
    ]


def _select_row(window, row):
    selection = window.view.selectionModel()
    selection.clearSelection()
    selection.select(window.model.index(row, 0), QItemSelectionModel.Select)


def _close(window):
    window.has_unsaved_changes = False
    window.close()


def test_number_keys_assign_classes(qapp, tmp_path):
    npz, files = _folder(tmp_path)
    classes = tmp_path / "classes.yaml"
    _write_classes(
        classes,
        [
            {"name": "surface"},
            {"name": "deep", "keystroke": "q"},
        ],
    )
    window = ImageBrowser()
    try:
        window.load_class_file(classes)
        assert _class_action_texts(window) == ["1: surface", "2: deep"]
        deep = _action_bound_to(window, "2")
        shortcuts = tuple(
            keymap.normalise_key(sc.toString(QKeySequence.PortableText))
            for sc in deep.shortcuts()
        )
        assert shortcuts == ("2", "Q")
        window.load_folder_from_path(str(npz))
        _select_row(window, 0)
        deep.trigger()
        assert window.image_categories[files[0]]["class_name"] == "deep"
    finally:
        _close(window)


def test_clashing_class_key_warns_and_number_still_works(qapp, tmp_path, capsys):
    npz, files = _folder(tmp_path)
    classes = tmp_path / "classes.yaml"
    _write_classes(classes, [{"name": "deep", "keystroke": "p"}])
    window = ImageBrowser()
    try:
        window.load_class_file(classes)
        printed = capsys.readouterr().out
        assert "P" in window.statusBar().currentMessage()
        assert "clashes with prompt_point" in printed
        point = _action_bound_to(window, "P")
        assert point.objectName() == "prompt_point"
        window.load_folder_from_path(str(npz))
        _select_row(window, 0)
        _action_bound_to(window, "1").trigger()
        assert window.image_categories[files[0]]["class_name"] == "deep"
    finally:
        _close(window)


def test_categories_from_json_get_number_keys(qapp, tmp_path):
    npz, _files = _folder(tmp_path)
    (tmp_path / "classifications.json").write_text(
        json.dumps(
            {
                "categories": [
                    {"id": 3, "name": "surface"},
                    {"id": 4, "name": "deep"},
                ],
                "images": [],
                "annotations": [],
            }
        ),
        encoding="utf-8",
    )
    window = ImageBrowser()
    try:
        assert not window.classes
        window.load_folder_from_path(str(npz))
        assert window._classes.classes == ["surface", "deep"]
        assert window.class_ids == {0: 3, 1: 4}
        assert _class_action_texts(window) == ["1: surface", "2: deep"]
        assert _action_bound_to(window, "1").text().endswith("surface")
        assert _action_bound_to(window, "2").text().endswith("deep")
    finally:
        _close(window)


def test_reload_resets_last_used_when_the_class_name_changes(qapp, tmp_path):
    classes = tmp_path / "classes.yaml"
    _write_classes(classes, [{"name": "surface"}, {"name": "deep"}])
    window = ImageBrowser()
    try:
        window.load_class_file(classes)
        window.last_used_class_idx = 0
        window._classes.last_used_class_idx = 0
        window.load_class_file(classes)
        assert window.last_used_class_idx == 0
        assert window._classes.last_used_class_idx == 0
        _write_classes(classes, [{"name": "other"}, {"name": "deep"}])
        window.load_class_file(classes)
        assert window.last_used_class_idx is None
        assert window._classes.last_used_class_idx is None
    finally:
        _close(window)


def test_window_classes_without_manager_still_get_number_keys(qapp):
    """Backup restore writes the window lists and does not touch ClassManager."""
    window = ImageBrowser()
    try:
        window.classes = ["surface", "deep"]
        window.class_keystrokes = {1: "p"}
        window.update_classes_menu()
        assert _class_action_texts(window) == ["1: surface", "2: deep"]
        assert "P" in window.statusBar().currentMessage()
        assert _action_bound_to(window, "P").objectName() == "prompt_point"
        shortcuts = tuple(
            keymap.normalise_key(sc.toString(QKeySequence.PortableText))
            for sc in _action_bound_to(window, "2").shortcuts()
        )
        assert shortcuts == ("2",)
    finally:
        _close(window)


def test_ambiguous_shortcut_names_both_actions(qapp, tmp_path):
    npz, _files = _folder(tmp_path)
    classes = tmp_path / "classes.yaml"
    _write_classes(classes, [{"name": "surface"}, {"name": "deep"}])
    window = ImageBrowser()
    try:
        window.load_class_file(classes)
        window.load_folder_from_path(str(npz))
        extra = QAction("extra action", window)
        extra.setObjectName("extra")
        extra.setShortcut(QKeySequence("2"))
        window.addAction(extra)
        window.update_classes_menu()
        window.show()
        window.setFocus()
        QApplication.processEvents()
        QTest.keyClick(window, Qt.Key_2)
        QApplication.processEvents()
        message = window.statusBar().currentMessage()
        assert message.startswith("Key 2 is bound twice:")
        names = {part.strip() for part in message.split(": ", 1)[1].split(",")}
        assert names == {"deep", "extra"}
    finally:
        _close(window)
