"""Reviewer identity and per-item time on grid classifications."""
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import QItemSelectionModel, QSettings as _RealQSettings

from symsorter.image_browser import ImageBrowser
from symsorter.ui.class_editor import ClassEditorDialog

TIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
KNOWN_TIME = "2026-12-10T05:12:33Z"


def _forbid_settings(monkeypatch):
    def boom(*_args, **_kwargs):
        raise AssertionError("QSettings consulted")

    monkeypatch.setattr("PySide6.QtCore.QSettings", boom)


def _ini_settings(monkeypatch, ini: Path, values: dict | None = None):
    """Point QSettings at a temp ini. Does not touch the user config."""
    store = _RealQSettings(str(ini), _RealQSettings.Format.IniFormat)
    for key, value in (values or {}).items():
        store.setValue(key, value)
    store.sync()
    seen = []

    def factory(*args, **_kwargs):
        seen.append(args)
        return _RealQSettings(str(ini), _RealQSettings.Format.IniFormat)

    monkeypatch.setattr("PySide6.QtCore.QSettings", factory)
    return seen


def _write_review(folder: Path, reviewer_id, reviewer_name, **extra):
    folder.mkdir(parents=True, exist_ok=True)
    payload = {"reviewer_id": reviewer_id, "reviewer_name": reviewer_name, **extra}
    (folder / "review.json").write_text(json.dumps(payload), encoding="utf-8")


def test_review_json_two_levels_up_is_used(tmp_path, monkeypatch):
    """reviewer-<id>/review.json is used from <pass>/images, two levels up."""
    from symsorter.reviewer import resolve_reviewer

    _forbid_settings(monkeypatch)
    images = tmp_path / "reviewer-R-X-1" / "blind" / "images"
    images.mkdir(parents=True)
    _write_review(
        tmp_path / "reviewer-R-X-1",
        "R-X-1",
        "Ada Lovelace",
        pass_name="blind",
    )
    assert resolve_reviewer(images) == ("R-X-1", "Ada Lovelace")


def test_nearest_review_json_wins(tmp_path, monkeypatch):
    from symsorter.reviewer import resolve_reviewer

    _forbid_settings(monkeypatch)
    images = tmp_path / "reviewer-R-X-1" / "blind" / "images"
    _write_review(tmp_path / "reviewer-R-X-1", "R-FAR", "Far")
    _write_review(images, "R-NEAR", "Near")
    assert resolve_reviewer(images) == ("R-NEAR", "Near")


def test_review_json_three_levels_up_is_used(tmp_path, monkeypatch):
    from symsorter.reviewer import resolve_reviewer

    _forbid_settings(monkeypatch)
    images = tmp_path / "reviewer-R-X-1" / "a" / "b" / "images"
    images.mkdir(parents=True)
    _write_review(tmp_path / "reviewer-R-X-1", "R-3", "Three")
    assert resolve_reviewer(images) == ("R-3", "Three")


def test_review_json_four_levels_up_uses_settings(tmp_path, monkeypatch):
    from symsorter.reviewer import resolve_reviewer

    images = tmp_path / "reviewer-R-X-1" / "a" / "b" / "c" / "images"
    images.mkdir(parents=True)
    _write_review(tmp_path / "reviewer-R-X-1", "R-FAR", "Far")
    seen = _ini_settings(
        monkeypatch,
        tmp_path / "settings.ini",
        {"reviewer/id": "R-9", "reviewer/name": "Grace"},
    )
    assert resolve_reviewer(images) == ("R-9", "Grace")
    assert seen[0][:2] == ("SymSorter", "SymSorter")


def test_settings_reviewer_when_no_review_json(tmp_path, monkeypatch):
    from symsorter.reviewer import resolve_reviewer

    folder = tmp_path / "plain"
    folder.mkdir()
    seen = _ini_settings(
        monkeypatch,
        tmp_path / "settings.ini",
        {"reviewer/id": "R-9", "reviewer/name": "Grace"},
    )
    assert resolve_reviewer(folder) == ("R-9", "Grace")
    assert seen[0][:2] == ("SymSorter", "SymSorter")

    empty = tmp_path / "empty.ini"
    _ini_settings(monkeypatch, empty, {})
    assert resolve_reviewer(folder) == (None, None)


def test_reviewer_module_imports_without_binding_qsettings():
    import symsorter.reviewer as reviewer

    assert not hasattr(reviewer, "QSettings")
    assert callable(reviewer.resolve_reviewer)


def _browser(qapp, folder: Path, filenames):
    for name in filenames:
        Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(folder / name)
    window = ImageBrowser()
    window.folder = str(folder)
    window.npz_file_path = folder / "embeddings.npz"
    window.embeddings = {name: np.ones(4, dtype=np.float32) for name in filenames}
    window.classes = ["turtle"]
    window.class_ids = {0: 3}
    window.class_keystrokes = {}
    window.class_descriptions = {}
    window.image_categories = {}
    window.hidden_flags = {}
    window.image_files = list(filenames)
    window.original_order = list(filenames)
    window.rebuild_model()
    return window


def _select(window, rows):
    selection = window.view.selectionModel()
    selection.clearSelection()
    for row in rows:
        selection.select(
            window.model.index(row, 0), QItemSelectionModel.SelectionFlag.Select
        )


def test_assign_records_time_and_save_writes_reviewer(qapp, tmp_path, monkeypatch):
    images = tmp_path / "reviewer-R-X-1" / "blind" / "images"
    images.mkdir(parents=True)
    _write_review(tmp_path / "reviewer-R-X-1", "R-X-1", "Ada Lovelace")
    _forbid_settings(monkeypatch)
    window = _browser(qapp, images, ["a.jpg"])
    try:
        _select(window, [0])
        window.assign_class_to_selected(0)
        info = window.image_categories["a.jpg"]
        assert info["class_id"] == 3
        assert info["class_name"] == "turtle"
        assert TIME_RE.fullmatch(info["time"])

        window.save_classifications_json()
        saved = json.loads((images / "classifications.json").read_text(encoding="utf-8"))
        assert saved["reviewer"] == {"id": "R-X-1", "name": "Ada Lovelace"}
        assert len(saved["annotations"]) == 1
        assert saved["annotations"][0]["time"] == info["time"]
        assert saved["annotations"][0]["category_name"] == "turtle"

        window.image_categories = {}
        assert window.load_classifications_json() is True
        assert window.image_categories["a.jpg"]["time"] == info["time"]
        assert window.image_categories["a.jpg"]["class_name"] == "turtle"
    finally:
        window.close()


def test_class_move_records_a_new_time():
    from symsorter.core.class_manager import ClassManager
    from symsorter.ui.class_editor import apply_class_removals

    manager = ClassManager()
    manager.add("surface")
    manager.add("deep")
    categories = {
        "a.jpg": {"class_id": 0, "class_name": "surface", "time": KNOWN_TIME},
        "b.jpg": {"class_id": 1, "class_name": "deep", "time": KNOWN_TIME},
    }

    def class_id_of(name):
        idx = manager.resolve(name)
        if idx is None:
            return None
        return manager.get_persistent_id(idx)

    assert apply_class_removals(categories, {"surface": "deep"}, class_id_of) is True
    moved = categories["a.jpg"]
    assert moved["class_name"] == "deep"
    assert moved["time"] != KNOWN_TIME
    assert TIME_RE.fullmatch(moved["time"])
    assert categories["b.jpg"]["time"] == KNOWN_TIME


def test_load_keeps_known_time_and_skips_missing(qapp, tmp_path):
    folder = tmp_path / "set"
    folder.mkdir()
    document = {
        "categories": [{"id": 3, "name": "turtle"}],
        "images": [
            {"id": 0, "file_name": "a.jpg"},
            {"id": 1, "file_name": "b.jpg"},
        ],
        "annotations": [
            {
                "id": 0,
                "image_id": 0,
                "category_id": 3,
                "category_name": "turtle",
                "time": KNOWN_TIME,
            },
            {"id": 1, "image_id": 1, "category_id": 3, "category_name": "turtle"},
        ],
    }
    (folder / "classifications.json").write_text(json.dumps(document), encoding="utf-8")
    window = ImageBrowser()
    window.npz_file_path = folder / "embeddings.npz"
    window.classes = []
    try:
        assert window.load_classifications_json() is True
        assert window.image_categories["a.jpg"]["time"] == KNOWN_TIME
        assert window.image_categories["a.jpg"]["class_name"] == "turtle"
        assert "time" not in window.image_categories["b.jpg"]
        assert window.image_categories["b.jpg"]["class_id"] == 3
    finally:
        window.close()


def test_old_classifications_load_unchanged(qapp, tmp_path, monkeypatch):
    """A file with no reviewer or time loads and re-saves without those fields."""
    folder = tmp_path / "set"
    folder.mkdir()
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(folder / "a.jpg")
    original = {
        "categories": [{"id": 0, "name": "turtle", "supercategory": "object"}],
        "images": [{"id": 0, "file_name": "a.jpg", "hidden": False}],
        "annotations": [
            {"id": 0, "image_id": 0, "category_id": 0, "category_name": "turtle"}
        ],
    }
    path = folder / "classifications.json"
    path.write_text(json.dumps(original), encoding="utf-8")
    _ini_settings(monkeypatch, tmp_path / "settings.ini", {})

    window = ImageBrowser()
    window.folder = str(folder)
    window.npz_file_path = folder / "embeddings.npz"
    window.embeddings = {"a.jpg": np.ones(4, dtype=np.float32)}
    window.classes = []
    window.hidden_flags = {}
    window.cached_dimensions = {}
    try:
        assert window.load_classifications_json() is True
        assert window.image_categories["a.jpg"] == {
            "class_id": 0,
            "class_name": "turtle",
        }
        window.save_classifications_json()
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert "reviewer" not in saved
        assert len(saved["annotations"]) == 1
        assert "time" not in saved["annotations"][0]
        assert saved["annotations"][0]["category_name"] == "turtle"
        assert saved["annotations"][0]["category_id"] == 0
    finally:
        window.close()


def test_backup_restore_does_not_invent_time(qapp):
    window = ImageBrowser()
    try:
        window.restore_from_backup({
            "image_categories": {
                "a.jpg": {"class_id": 0, "class_name": "turtle"},
                "b.jpg": {
                    "class_id": 1,
                    "class_name": "deep",
                    "time": KNOWN_TIME,
                },
            },
            "hidden_flags": {},
        })
        assert window.image_categories["a.jpg"] == {
            "class_id": 0,
            "class_name": "turtle",
        }
        assert window.image_categories["b.jpg"]["time"] == KNOWN_TIME
    finally:
        window.close()


def _arm_classes(window, names, ids, aliases=None):
    manager = window._classes
    manager.classes = list(names)
    manager.class_ids = dict(ids)
    manager.id_to_index = {cid: idx for idx, cid in ids.items()}
    manager.aliases = dict(aliases or {})
    window.classes = manager.classes
    window.class_ids = manager.class_ids


def _write_classifications(folder, document):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "classifications.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _open_for_load(folder):
    window = ImageBrowser()
    window.folder = str(folder)
    window.npz_file_path = folder / "embeddings.npz"
    return window


def test_load_keeps_removed_class_when_its_id_is_reused(qapp, tmp_path):
    """category_name wins over a category id that now belongs to another class."""
    folder = tmp_path / "set"
    _write_classifications(
        folder,
        {
            "categories": [{"id": 0, "name": "newt"}],
            "images": [
                {"id": 0, "file_name": "a.jpg"},
                {"id": 1, "file_name": "b.jpg"},
            ],
            "annotations": [
                {"id": 0, "image_id": 0, "category_id": 0, "category_name": "C"},
                {"id": 1, "image_id": 1, "category_id": 0, "category_name": "C"},
            ],
        },
    )
    window = _open_for_load(folder)
    seen = []
    window.statusBar().showMessage = lambda text, timeout=0: seen.append(text)
    try:
        _arm_classes(window, ["newt"], {0: 0})
        assert window.load_classifications_json() is True
        assert window.image_categories["a.jpg"]["class_name"] == "C"
        assert window.image_categories["b.jpg"]["class_name"] == "C"
        assert seen == [
            "2 labels use a class name that is not in the current class list"
        ]
    finally:
        window.close()


def test_load_resolves_alias_to_the_current_name(qapp, tmp_path):
    folder = tmp_path / "set"
    _write_classifications(
        folder,
        {
            "categories": [{"id": 0, "name": "newt"}],
            "images": [{"id": 0, "file_name": "a.jpg"}],
            "annotations": [
                {"id": 0, "image_id": 0, "category_id": 0, "category_name": "surface"}
            ],
        },
    )
    window = _open_for_load(folder)
    try:
        _arm_classes(window, ["seafloor"], {0: 7}, aliases={0: ["surface"]})
        assert window.load_classifications_json() is True
        assert window.image_categories["a.jpg"]["class_name"] == "seafloor"
        assert window.image_categories["a.jpg"]["class_id"] == 7
        assert "not in the current class list" not in window.statusBar().currentMessage()
    finally:
        window.close()


def test_old_id_only_file_loads_through_its_own_categories(qapp, tmp_path):
    """No category_name: the id is the file's category id, not a class-list index."""
    folder = tmp_path / "set"
    _write_classifications(
        folder,
        {
            "categories": [{"id": 4, "name": "turtle"}],
            "images": [{"id": 0, "file_name": "a.jpg"}],
            "annotations": [{"id": 0, "image_id": 0, "category_id": 4}],
        },
    )
    window = _open_for_load(folder)
    try:
        # Index 4 is not turtle. The file's categories say id 4 is turtle.
        _arm_classes(window, ["newt", "turtle"], {0: 0, 1: 4})
        assert window.load_classifications_json() is True
        assert window.image_categories["a.jpg"]["class_name"] == "turtle"
        assert window.image_categories["a.jpg"]["class_id"] == 4
        assert "not in the current class list" not in window.statusBar().currentMessage()
    finally:
        window.close()


def test_load_does_not_relabel_by_class_list_index(qapp, tmp_path):
    folder = tmp_path / "set"
    _write_classifications(
        folder,
        {
            "categories": [{"id": 5, "name": "turtle"}],
            "images": [{"id": 0, "file_name": "a.jpg"}],
            "annotations": [{"id": 0, "image_id": 0, "category_id": 0}],
        },
    )
    window = _open_for_load(folder)
    seen = []
    window.statusBar().showMessage = lambda text, timeout=0: seen.append(text)
    try:
        _arm_classes(window, ["newt"], {0: 0})
        assert window.load_classifications_json() is True
        assert "a.jpg" in window.image_categories
        assert window.image_categories["a.jpg"]["class_name"] != "newt"
        assert window.image_categories["a.jpg"]["class_name"] == "0"
        assert seen == [
            "1 label uses a class name that is not in the current class list"
        ]
    finally:
        window.close()


def test_rename_then_save_writes_the_current_category_name(qapp, tmp_path, monkeypatch):
    folder = tmp_path / "set"
    folder.mkdir()
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(folder / "a.jpg")
    _ini_settings(monkeypatch, tmp_path / "settings.ini", {})
    classes = folder / "classes.yaml"
    window = ImageBrowser()
    try:
        window._classes.add("surface")
        window._classes.save(classes)
        window.load_class_file(classes)
        window.folder = str(folder)
        window.npz_file_path = folder / "embeddings.npz"
        window.embeddings = {"a.jpg": np.ones(4, dtype=np.float32)}
        window.hidden_flags = {}
        window.cached_dimensions = {}
        window.image_categories = {
            "a.jpg": {"class_id": window.class_ids[0], "class_name": "surface"},
        }

        def edit(self):
            for col in range(self.table.columnCount()):
                item = self.table.horizontalHeaderItem(col)
                if item is not None and item.text() == "Name":
                    self.table.item(0, col).setText("seafloor")
                    break
            self.save_classes()
            return self.result()

        monkeypatch.setattr(ClassEditorDialog, "exec", edit)
        window.edit_classes()
        assert window.image_categories["a.jpg"]["class_name"] == "surface"
        window.save_classifications_json()
        saved = json.loads((folder / "classifications.json").read_text(encoding="utf-8"))
        assert saved["annotations"][0]["category_name"] == "seafloor"
        assert saved["annotations"][0]["category_id"] == window.class_ids[0]
    finally:
        window.close()


def test_resave_keeps_reviewer_loaded_from_classifications(qapp, tmp_path, monkeypatch):
    """No review.json and no settings: the reviewer already in the file stays."""
    folder = tmp_path / "set"
    folder.mkdir()
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(folder / "a.jpg")
    _ini_settings(monkeypatch, tmp_path / "settings.ini", {})
    document = {
        "categories": [{"id": 0, "name": "turtle"}],
        "images": [{"id": 0, "file_name": "a.jpg"}],
        "annotations": [
            {"id": 0, "image_id": 0, "category_id": 0, "category_name": "turtle"}
        ],
        "reviewer": {"id": "R-1", "name": "Ada"},
    }
    path = folder / "classifications.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    window = ImageBrowser()
    window.folder = str(folder)
    window.npz_file_path = folder / "embeddings.npz"
    window.embeddings = {"a.jpg": np.ones(4, dtype=np.float32)}
    window.classes = []
    window.hidden_flags = {}
    window.cached_dimensions = {}
    try:
        assert window.load_classifications_json() is True
        window.save_classifications_json()
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert saved["reviewer"] == {"id": "R-1", "name": "Ada"}
    finally:
        window.close()


def test_missing_file_does_not_keep_a_previous_reviewer(qapp, tmp_path, monkeypatch):
    """Loading a folder with no classifications.json drops the reviewer from the last one."""
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(first / "a.jpg")
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(second / "b.jpg")
    _ini_settings(monkeypatch, tmp_path / "settings.ini", {})
    (first / "classifications.json").write_text(
        json.dumps(
            {
                "categories": [{"id": 0, "name": "turtle"}],
                "images": [{"id": 0, "file_name": "a.jpg"}],
                "annotations": [
                    {
                        "id": 0,
                        "image_id": 0,
                        "category_id": 0,
                        "category_name": "turtle",
                    }
                ],
                "reviewer": {"id": "R-1", "name": "Ada"},
            }
        ),
        encoding="utf-8",
    )
    window = ImageBrowser()
    window.folder = str(first)
    window.npz_file_path = first / "embeddings.npz"
    window.embeddings = {"a.jpg": np.ones(4, dtype=np.float32)}
    window.classes = []
    window.hidden_flags = {}
    window.cached_dimensions = {}
    try:
        assert window.load_classifications_json() is True
        window.folder = str(second)
        window.npz_file_path = second / "embeddings.npz"
        window.embeddings = {"b.jpg": np.ones(4, dtype=np.float32)}
        assert window.load_classifications_json() is False
        window.save_classifications_json()
        saved = json.loads((second / "classifications.json").read_text(encoding="utf-8"))
        assert "reviewer" not in saved
    finally:
        window.close()


def test_settings_reviewer_beats_the_one_stored_in_the_file(qapp, tmp_path, monkeypatch):
    folder = tmp_path / "set"
    folder.mkdir()
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(folder / "a.jpg")
    _ini_settings(
        monkeypatch,
        tmp_path / "settings.ini",
        {"reviewer/id": "R-9", "reviewer/name": "Grace"},
    )
    path = folder / "classifications.json"
    path.write_text(
        json.dumps(
            {
                "categories": [{"id": 0, "name": "turtle"}],
                "images": [{"id": 0, "file_name": "a.jpg"}],
                "annotations": [
                    {
                        "id": 0,
                        "image_id": 0,
                        "category_id": 0,
                        "category_name": "turtle",
                    }
                ],
                "reviewer": {"id": "R-1", "name": "Ada"},
            }
        ),
        encoding="utf-8",
    )
    window = ImageBrowser()
    window.folder = str(folder)
    window.npz_file_path = folder / "embeddings.npz"
    window.embeddings = {"a.jpg": np.ones(4, dtype=np.float32)}
    window.classes = []
    window.hidden_flags = {}
    window.cached_dimensions = {}
    try:
        assert window.load_classifications_json() is True
        window.save_classifications_json()
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert saved["reviewer"] == {"id": "R-9", "name": "Grace"}
    finally:
        window.close()
