"""Assigning a class from the main grid (keys / Classes menu)."""
import numpy as np
from PIL import Image
from PySide6.QtCore import QItemSelectionModel, Qt

from symsorter.image_browser import ImageBrowser


def make_browser(qapp, tmp_path, n=5):
    files = []
    for i in range(n):
        f = f"f{i}.jpg"
        Image.fromarray(np.full((32, 32, 3), i * 40, np.uint8)).save(tmp_path / f)
        files.append(f)
    b = ImageBrowser()
    b.folder = str(tmp_path)
    b.embeddings = {f: np.ones(4) * (i + 1) for i, f in enumerate(files)}
    b.classes = ["clipboard", "bottom"]
    b.class_ids = {0: 0, 1: 1}
    b.image_categories = {}
    b.image_files = list(files)
    b.original_order = list(files)
    b.class_filter_combo.blockSignals(True)
    b.class_filter_combo.addItems(["Unallocated"]) if b.class_filter_combo.findText("Unallocated") < 0 else None
    b.class_filter_combo.setCurrentText("Unallocated")
    b.class_filter_combo.blockSignals(False)
    b.rebuild_model()
    return b, files


def select_rows(b, rows):
    sel = b.view.selectionModel()
    sel.clearSelection()
    for r in rows:
        sel.select(b.model.index(r, 0), QItemSelectionModel.Select)


def test_assign_class_records_and_hides_without_error(qapp, tmp_path):
    b, files = make_browser(qapp, tmp_path)
    select_rows(b, [1, 3])
    b.assign_class_to_selected(1)
    assert b.image_categories[files[1]]["class_name"] == "bottom"
    assert b.image_categories[files[3]]["class_name"] == "bottom"
    remaining = [b.model.item(r).data(Qt.UserRole) for r in range(b.model.rowCount())]
    assert remaining == [files[0], files[2], files[4]]
    b.close()


def test_loaded_rows_follow_items_after_rows_are_hidden(qapp, tmp_path):
    b, files = make_browser(qapp, tmp_path)
    ph = b.placeholder_icon.cacheKey()
    real = b.style().standardIcon(b.style().StandardPixmap.SP_FileIcon)
    for r in (0, 4):                                  # rows 0 and 4 have thumbnails
        b.model.item(r).setIcon(real)
    b.loaded_images.clear()
    b.loaded_images.update({0, 4})
    select_rows(b, [1, 2])
    b.assign_class_to_selected(0)
    # f4 moved from row 4 to row 2 and still has its thumbnail; f3 (row 1) has none
    rows = {b.model.item(r).data(Qt.UserRole): r for r in range(b.model.rowCount())}
    assert b.loaded_images == {rows[files[0]], rows[files[4]]}
    assert b.model.item(rows[files[3]]).icon().cacheKey() == ph
    b.close()


def test_update_model_with_categories_sets_tooltips(qapp, tmp_path):
    b, files = make_browser(qapp, tmp_path)
    b.image_categories[files[0]] = {"class_id": 0, "class_name": "clipboard"}
    b.update_model_with_categories()
    assert "clipboard" in b.model.item(0).toolTip()
    assert "Unallocated" in b.model.item(1).toolTip()
    b.close()


def test_assign_reports_in_status_bar(qapp, tmp_path):
    b, files = make_browser(qapp, tmp_path)
    select_rows(b, [0, 1])
    b.assign_class_to_selected(1)
    assert "Assigned 2" in b.statusBar().currentMessage() and "bottom" in b.statusBar().currentMessage()
    b.close()


def test_assign_in_all_images_says_frames_stay(qapp, tmp_path):
    b, files = make_browser(qapp, tmp_path)
    b.class_filter_combo.blockSignals(True)
    if b.class_filter_combo.findText("All Images") < 0:
        b.class_filter_combo.addItem("All Images")
    b.class_filter_combo.setCurrentText("All Images")
    b.class_filter_combo.blockSignals(False)
    select_rows(b, [0])
    b.assign_class_to_selected(0)
    msg = b.statusBar().currentMessage()
    assert "Assigned 1" in msg and "Unallocated" in msg
    assert b.model.rowCount() == len(files)
    b.close()
