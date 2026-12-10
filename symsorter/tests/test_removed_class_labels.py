"""Labels of a removed class never take the id of a class added after it.

Scenario: classes A (id 0) and C (id 1). A folder that is not open holds
labels of C. C is removed and "newt" is added; ClassManager.add gives newt
id 1, C's old id. Opening, saving, reloading and exporting that folder must
never turn a C label into newt.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from symsorter.commands.prepare_dataset import (
    prepare_dataset_command,
    update_json_from_symsorter_command,
)
from symsorter.core.class_manager import ClassManager
from symsorter.core.folder_flow import adopt_categories
from symsorter.image_browser import ImageBrowser
from symsorter.io import export_dialogs


def _manager_after_removing_c(tmp_path: Path) -> Path:
    """Class file where C (id 1) was removed and newt then took id 1."""
    manager = ClassManager()
    manager.add("A")
    manager.add("C")
    manager.remove(1)
    newt_id = manager.add("newt")
    assert newt_id == 1  # the id C had
    return manager.save(tmp_path / "classes.yaml")


def _folder_with_c_labels(folder: Path) -> None:
    """A folder labelled while C still existed: a.jpg is C, b.jpg is A."""
    folder.mkdir(parents=True)
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(folder / name)
    (folder / "classifications.json").write_text(
        json.dumps(
            {
                "categories": [{"id": 0, "name": "A"}, {"id": 1, "name": "C"}],
                "images": [
                    {"id": 0, "file_name": "a.jpg"},
                    {"id": 1, "file_name": "b.jpg"},
                    {"id": 2, "file_name": "c.jpg"},
                ],
                "annotations": [
                    {"id": 0, "image_id": 0, "category_id": 1, "category_name": "C"},
                    {"id": 1, "image_id": 1, "category_id": 0, "category_name": "A"},
                ],
            }
        ),
        encoding="utf-8",
    )


def _open(folder: Path, class_file: Path) -> ImageBrowser:
    window = ImageBrowser()
    window.load_class_file(class_file)
    window.folder = str(folder)
    window.npz_file_path = folder / "embeddings.npz"
    window.embeddings = {n: np.ones(4, dtype=np.float32) for n in ("a.jpg", "b.jpg", "c.jpg")}
    window.hidden_flags = {}
    window.cached_dimensions = {}
    assert window.load_classifications_json() is True
    return window


def _saved(folder: Path) -> dict:
    return json.loads((folder / "classifications.json").read_text(encoding="utf-8"))


def _category_of(doc: dict, file_name: str) -> dict:
    image_id = next(i["id"] for i in doc["images"] if i["file_name"] == file_name)
    ann = next(a for a in doc["annotations"] if a["image_id"] == image_id)
    cat = next(c for c in doc["categories"] if c["id"] == ann["category_id"])
    assert cat["name"] == ann["category_name"]
    return cat


def test_unresolved_label_has_no_class_id_in_memory(qapp, tmp_path):
    folder = tmp_path / "set"
    _folder_with_c_labels(folder)
    window = _open(folder, _manager_after_removing_c(tmp_path))
    try:
        assert window.image_categories["a.jpg"]["class_name"] == "C"
        assert window.image_categories["a.jpg"]["class_id"] is None
        assert window.image_categories["b.jpg"]["class_id"] == 0
    finally:
        window.close()


def test_save_gives_a_removed_class_its_own_category(qapp, tmp_path):
    folder = tmp_path / "set"
    _folder_with_c_labels(folder)
    window = _open(folder, _manager_after_removing_c(tmp_path))
    try:
        window.image_categories["c.jpg"] = {"class_id": 1, "class_name": "newt"}
        window.save_classifications_json()
    finally:
        window.close()

    doc = _saved(folder)
    c_cat = _category_of(doc, "a.jpg")
    assert c_cat["name"] == "C"
    assert c_cat["removed"] is True
    assert c_cat["id"] not in (0, 1)
    a_cat = _category_of(doc, "b.jpg")
    assert (a_cat["id"], a_cat["name"]) == (0, "A")
    newt = _category_of(doc, "c.jpg")
    assert (newt["id"], newt["name"]) == (1, "newt")
    assert "removed" not in newt
    # Every category id is used once.
    ids = [c["id"] for c in doc["categories"]]
    assert len(ids) == len(set(ids))


def test_reload_after_save_keeps_the_removed_class(qapp, tmp_path):
    folder = tmp_path / "set"
    _folder_with_c_labels(folder)
    class_file = _manager_after_removing_c(tmp_path)
    window = _open(folder, class_file)
    try:
        window.save_classifications_json()
    finally:
        window.close()
    window = _open(folder, class_file)
    try:
        assert window.image_categories["a.jpg"]["class_name"] == "C"
        assert window.image_categories["a.jpg"]["class_id"] is None
        assert window.classes == ["A", "newt"]
    finally:
        window.close()


def test_several_labels_of_one_removed_class_share_one_category(qapp, tmp_path):
    folder = tmp_path / "set"
    _folder_with_c_labels(folder)
    window = _open(folder, _manager_after_removing_c(tmp_path))
    try:
        window.image_categories["c.jpg"] = {"class_id": None, "class_name": "C"}
        window.save_classifications_json()
    finally:
        window.close()
    doc = _saved(folder)
    removed = [c for c in doc["categories"] if c.get("removed")]
    assert [c["name"] for c in removed] == ["C"]
    assert _category_of(doc, "a.jpg")["id"] == _category_of(doc, "c.jpg")["id"]


def test_removed_categories_are_not_adopted_as_classes():
    manager = ClassManager()
    adopt_categories(
        manager,
        [{"id": 0, "name": "A"}, {"id": 2, "name": "C", "removed": True}],
    )
    assert manager.classes == ["A"]
    assert manager.resolve("C") is None


def test_yolo_indices_use_current_list_order_and_skip_removed():
    from symsorter.io.export_dialogs import yolo_class_indices

    manager = ClassManager()
    manager.add("A")
    manager.add("C")
    manager.remove(1)
    manager.add("newt")
    manager.move(1, 0)  # list order: newt, A; ids: newt 1, A 0
    categories = {
        "a.jpg": {"class_id": None, "class_name": "C"},
        "b.jpg": {"class_id": 0, "class_name": "A"},
        "c.jpg": {"class_id": 1, "class_name": "newt"},
    }
    indices, skipped = yolo_class_indices(categories, manager)
    assert indices == {"b.jpg": 1, "c.jpg": 0}
    assert skipped == 1


def test_yolo_export_skips_removed_class_labels(qapp, tmp_path, monkeypatch):
    folder = tmp_path / "set"
    _folder_with_c_labels(folder)
    out = tmp_path / "yolo"
    out.mkdir()
    window = _open(folder, _manager_after_removing_c(tmp_path))
    try:
        window.image_categories["c.jpg"] = {"class_id": 1, "class_name": "newt"}
        monkeypatch.setattr(
            export_dialogs.QFileDialog,
            "getExistingDirectory",
            staticmethod(lambda *a, **k: str(out)),
        )
        window.export_yolo_annotations()
    finally:
        window.close()
    classes = (out / "classes.txt").read_text().splitlines()
    assert classes == ["A", "newt"]
    assert not (out / "labels" / "a.txt").exists()
    assert (out / "labels" / "b.txt").read_text().split()[0] == "0"
    assert (out / "labels" / "c.txt").read_text().split()[0] == "1"


def _labelme_frame(root: Path, label: str) -> Path:
    Image.new("RGB", (400, 300), color=(100, 120, 140)).save(root / "frame_001.jpg")
    ann = root / "frame_001.json"
    ann.write_text(
        json.dumps(
            {
                "imagePath": "frame_001.jpg",
                "shapes": [
                    {"label": label, "shape_type": "rectangle", "points": [[100, 80], [220, 200]]}
                ],
            }
        ),
        encoding="utf-8",
    )
    return ann


def test_update_json_skips_labels_of_removed_classes(tmp_path, capsys):
    ann_path = _labelme_frame(tmp_path, "old_label")
    out_dir = tmp_path / "prepared"
    prepare_dataset_command(root=tmp_path, out_dir=out_dir, thumb_size=224, context_scale=1.6)
    thumb = json.loads((out_dir / "symsorter_prepare_map.json").read_text())["entries"][0]["thumb_file"]
    (out_dir / "classifications.json").write_text(
        json.dumps(
            {
                "images": [{"id": 0, "file_name": thumb}],
                "categories": [
                    {"id": 1, "name": "newt"},
                    {"id": 2, "name": "C", "removed": True},
                ],
                "annotations": [
                    {"id": 0, "image_id": 0, "category_id": 2, "category_name": "C"}
                ],
            }
        ),
        encoding="utf-8",
    )
    capsys.readouterr()
    update_json_from_symsorter_command(prepared_dir=out_dir, source_root=tmp_path, replace_label=True)
    shape = json.loads(ann_path.read_text())["shapes"][0]
    assert shape["label"] == "old_label"
    assert "symsorter" not in shape
    assert "1 label of a removed or unknown class skipped" in capsys.readouterr().out


def test_update_json_skips_ids_with_no_category(tmp_path, capsys):
    _labelme_frame(tmp_path, "old_label")
    out_dir = tmp_path / "prepared"
    prepare_dataset_command(root=tmp_path, out_dir=out_dir, thumb_size=224, context_scale=1.6)
    thumb = json.loads((out_dir / "symsorter_prepare_map.json").read_text())["entries"][0]["thumb_file"]
    (out_dir / "classifications.json").write_text(
        json.dumps(
            {
                "images": [{"id": 0, "file_name": thumb}],
                "categories": [{"id": 1, "name": "newt"}],
                "annotations": [{"id": 0, "image_id": 0, "category_id": 9}],
            }
        ),
        encoding="utf-8",
    )
    capsys.readouterr()
    update_json_from_symsorter_command(prepared_dir=out_dir, source_root=tmp_path)
    assert "1 label of a removed or unknown class skipped" in capsys.readouterr().out
