"""Re-sorting the grid (double-click similarity, sort by class) must not reload thumbnails.

Before the fix every rebuild_model() went through update_grid_layout() ->
reload_images_with_new_size(), which cleared the icon cache, greyed every tile and re-decoded
every image from disk, even though the thumbnail size had not changed.
"""
from unittest.mock import MagicMock

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon, QPixmap, QStandardItemModel
from PySide6.QtWidgets import QListView

from symsorter.core.loader_ops import LoaderOpsMixin
from symsorter.ui.model_ops import ModelOpsMixin
from symsorter.ui.view_controls import ViewControlsMixin


def _icon(color=Qt.red):
    pm = QPixmap(8, 8)
    pm.fill(color)
    return QIcon(pm)


def _layout_obj(qapp):
    obj = ViewControlsMixin.__new__(ViewControlsMixin)
    obj.view = QListView()
    obj.model = QStandardItemModel()
    from PySide6.QtGui import QStandardItem
    obj.model.appendRow(QStandardItem("x"))
    obj.view.setModel(obj.model)
    obj.icon_size = 128
    obj.show_classification_labels = False
    obj.current_sort_mode = None
    obj.placeholder_icon = MagicMock()
    obj._blank_icon_cache = {}
    obj.reload_images_with_new_size = MagicMock()
    return obj


def test_layout_does_not_reload_when_size_unchanged(qapp):
    obj = _layout_obj(qapp)
    obj.update_grid_layout()   # first layout: thumbnails are built at this size
    obj.update_grid_layout()   # e.g. rebuild after a similarity sort
    obj.reload_images_with_new_size.assert_not_called()


def test_layout_reloads_after_size_change(qapp):
    obj = _layout_obj(qapp)
    obj.update_grid_layout()
    obj.icon_size = 160
    obj.update_grid_layout()
    obj.reload_images_with_new_size.assert_called_once()


class _Browser(ModelOpsMixin, LoaderOpsMixin):
    pass


def _browser(qapp, files, cached):
    b = _Browser.__new__(_Browser)
    b.model = QStandardItemModel()
    b.image_files = list(files)
    b.icon_size = 128
    b.crop_size = None
    b.loaded_images = set()
    b.image_categories = {}
    b.placeholder_icon = _icon(Qt.gray)
    icons = {f: _icon() for f in cached}
    b.get_cached_icon = lambda fn, size, crop, variant=None: icons.get(fn)
    b.get_cached_raw_image = lambda fn: None
    b.load_visible_images = MagicMock()
    b.items_by_filename = {}
    return b


def test_rebuild_marks_only_rows_with_icons_as_loaded(qapp):
    b = _browser(qapp, ["a.jpg", "b.jpg", "c.jpg", "d.jpg"], cached={"a.jpg", "c.jpg"})
    b.rebuild_model()
    b.loaded_images = {0, 1, 2, 3}       # everything had been loaded in the old order
    b.image_files = ["d.jpg", "c.jpg", "b.jpg", "a.jpg"]  # similarity re-sort
    b.rebuild_model()
    # a and c have icons (rows 3 and 1); b and d must be (re)requested
    assert b.loaded_images == {1, 3}
    b.load_visible_images.assert_called()


def test_late_worker_result_for_moved_file_is_ignored(qapp):
    b = _browser(qapp, ["a.jpg", "b.jpg"], cached=set())
    b.rebuild_model()
    before = b.model.item(0).icon().cacheKey()
    b.on_worker_image(0, _icon(Qt.blue), "/fake/b.jpg")  # row 0 now holds a.jpg
    assert b.model.item(0).icon().cacheKey() == before
    b.on_worker_image(0, _icon(Qt.blue), "/fake/a.jpg")
    assert b.model.item(0).icon().cacheKey() != before


def test_layout_keeps_loaded_icons_when_size_unchanged(qapp):
    from PySide6.QtGui import QStandardItem
    obj = ViewControlsMixin.__new__(ViewControlsMixin)
    obj.view = QListView()
    obj.model = QStandardItemModel()
    for fn in ("a.jpg", "b.jpg"):
        it = QStandardItem()
        it.setData(fn, Qt.UserRole)
        obj.model.appendRow(it)
    obj.view.setModel(obj.model)
    obj.icon_size = 128
    obj.show_classification_labels = False
    obj.current_sort_mode = None
    obj._blank_icon_cache = {}
    obj.reload_images_with_new_size = MagicMock()
    obj.loaded_images = {0}
    obj.update_grid_layout()
    real = _icon()
    obj.model.item(0).setIcon(real)
    obj.update_grid_layout()
    assert obj.model.item(0).icon().cacheKey() == real.cacheKey()


def test_loading_a_folder_drops_thumbnails_of_the_previous_folder(qapp, tmp_path, monkeypatch):
    import numpy as np
    import symsorter.core.loader_ops as lo
    from symsorter.core.cache_manager import CacheManager

    (tmp_path / "a.jpg").write_bytes(b"x")
    npz = tmp_path / "enc.npz"
    npz.write_bytes(b"x")
    monkeypatch.setattr(lo, "load_existing_embeddings", lambda p: ({"a.jpg": np.ones(4)}, {}, {}))
    b = LoaderOpsMixin.__new__(LoaderOpsMixin)
    b.model = QStandardItemModel()
    b.loaded_images = set()
    b.placeholder_icon = _icon(Qt.gray)
    b._cache = CacheManager()
    b._cache.cache_icon("a.jpg", 128, None, _icon())       # same name, previous folder
    b.load_image_batch = MagicMock()
    b.load_folder_from_path(str(npz))
    assert b._cache.get_cached_icon("a.jpg", 128, None) is None


def test_filter_change_keeps_thumbnail_cache(qapp):
    from symsorter.core.cache_manager import CacheManager
    b = _browser(qapp, ["a.jpg", "b.jpg"], cached=set())
    b._cache = CacheManager()
    b._cache.cache_icon("c.jpg", 128, None, _icon())   # loaded earlier under another filter
    b.get_cached_icon = b._cache.get_cached_icon
    b.active_workers, b.thread_pool = [], MagicMock()
    b.stop_background_loading = MagicMock()
    b.image_files = ["c.jpg", "d.jpg"]                  # new filter
    b.rebuild_model_after_filter()
    assert b._cache.get_cached_icon("c.jpg", 128, None) is not None
    assert b.loaded_images == {0}                       # c reused, d still to load
