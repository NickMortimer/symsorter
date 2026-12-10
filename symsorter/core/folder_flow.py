from pathlib import Path
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QFileDialog
from PySide6.QtGui import QStandardItem, QIcon
from PySide6.QtCore import Qt, QSize
import os
import json

from .class_manager import class_id_text


def unknown_class_message(count: int) -> str:
    """One status-bar line for labels whose name is not a current class."""
    if count == 1:
        return "1 label uses a class name that is not in the current class list"
    return f"{count} labels use a class name that is not in the current class list"


def reviewer_from_coco(coco) -> tuple | None:
    """``(id, name)`` stored on a classifications file, or None."""
    rev = coco.get("reviewer") if isinstance(coco, dict) else None
    if not isinstance(rev, dict):
        return None
    rid = rev.get("id")
    name = rev.get("name")
    rid = str(rid).strip() if rid is not None else ""
    name = str(name).strip() if name is not None else ""
    if not rid and not name:
        return None
    return (rid or None, name or None)


def _resolved_class(manager, name: str):
    """``(current name, persistent id)`` or None when ``name`` is not a class or alias."""
    if manager is None or not name:
        return None
    idx = manager.resolve(name)
    if not isinstance(idx, int):
        return None
    classes = getattr(manager, "classes", None) or []
    if idx < 0 or idx >= len(classes):
        return None
    return classes[idx], int(manager.get_persistent_id(idx))


def label_from_annotation(ann, categories_by_id, manager):
    """``(class_name, class_id, unresolved)`` for one COCO annotation.

    Prefer ``category_name``, mapped through ``ClassManager.resolve`` so an
    alias becomes the current name. Use ``category_id`` only when the
    annotation has no ``category_name``, and then only through the file's own
    categories. Never ``classes[category_id]``. A name that resolves to no
    current class is kept as stored, reported unresolved, and gets class id
    None: its stored id may now belong to another class.
    """
    cid = int(ann["category_id"])
    raw = ann.get("category_name")
    stored = str(raw).strip() if raw is not None else ""
    if stored:
        resolved = _resolved_class(manager, stored)
        if resolved is not None:
            return resolved[0], resolved[1], False
        return stored, None, True
    name = categories_by_id.get(cid)
    if name is None:
        return str(cid), None, True
    name = str(name).strip()
    resolved = _resolved_class(manager, name)
    if resolved is not None:
        return resolved[0], resolved[1], False
    return name, None, True


def adopt_categories(manager, categories) -> None:
    """Replace ``manager``'s classes with COCO categories, keeping category ids.

    Number keys then come from ``bindings``, the same rules as a class file.
    Names are not run through ``add``: a classifications file may repeat a
    name, and ``add`` would refuse the second one and fail the whole load.
    Categories marked ``removed`` hold labels of deleted classes; they are
    not classes.
    """
    manager.classes = []
    manager.class_keystrokes = {}
    manager.class_descriptions = {}
    manager.class_ids = {}
    manager.id_to_index = {}
    manager.aliases = {}
    manager.colours = {}
    for cat in categories:
        if cat.get("removed"):
            continue
        idx = len(manager.classes)
        manager.classes.append(str(cat["name"]))
        raw = str(cat.get("keystroke") or "").strip()
        if raw:
            manager.class_keystrokes[idx] = raw
        desc = str(cat.get("description") or "").strip()
        if desc:
            manager.class_descriptions[idx] = desc
        cid = int(cat.get("id", idx))
        manager.class_ids[idx] = cid
        manager.id_to_index[cid] = idx


class FolderFlowMixin:
    def load_folder(self):
        npz_file, _ = QFileDialog.getOpenFileName(
            self, "Select Embeddings File", "", "NPZ files (*.npz);;All files (*)"
        )
        if npz_file:
            self.load_folder_from_path(npz_file)

    def load_folder_from_path(self, npz_file):
        npz_path = Path(npz_file)
        if not npz_path.exists():
            print(f"NPZ file not found: {npz_path}")
            return

        self.folder = str(npz_path.parent)
        self.npz_file_path = npz_path
        print(f"Loading embeddings from {npz_path}")
        self.embeddings, self.cached_dimensions, self.embedding_metadata = self._load_embeddings(npz_path)

        self.hidden_flags = {}
        self.image_categories = {}

        json_loaded = self.load_classifications_json()
        if not json_loaded:
            self.check_and_offer_backup_restore()
            print("No classifications JSON file found - starting with empty classifications")

        self.has_unsaved_changes = False
        self.update_window_title()
        self.start_auto_backup()

        if not self.embeddings:
            print("No embeddings loaded!")
            return

        if hasattr(self, "clear_thumbnail_cache"):
            self.clear_thumbnail_cache()
        self.model.clear()
        self.loaded_images.clear()
        for w in self.active_workers:
            w.stop()
        self.active_workers.clear()
        self.thread_pool.clear()

        self.class_filter_combo.setCurrentText("Unallocated")

        folder_path = Path(self.folder)
        self.image_files = [fn for fn in self.embeddings.keys()
                            if (folder_path / fn).exists()
                            and not self.hidden_flags.get(fn, False)
                            and fn not in self.image_categories]
        self.original_order = self.image_files.copy()

        print(f"Found {len(self.image_files)} images with embeddings")

        for file in self.image_files:
            item = QStandardItem()
            item.setIcon(self.placeholder_icon)
            item.setEditable(False)
            item.setData(file, Qt.UserRole)
            display_name = os.path.basename(file)
            if file in self.image_categories:
                info = self.image_categories[file]
                tip = f"File: {display_name}\nClass: {info['class_name']} ({class_id_text(info.get('class_id'))})"
            else:
                tip = f"File: {display_name}\nClass: Unallocated"
            item.setToolTip(tip)
            self.model.appendRow(item)

        print(f"Added {self.model.rowCount()} items to model")

        padding = max(10, self.icon_size // 20)
        grid_size = self.icon_size + padding
        self.view.setGridSize(QSize(grid_size, grid_size))
        self.view.setIconSize(QSize(self.icon_size, self.icon_size))
        spacing = max(2, self.icon_size // 50)
        self.view.setSpacing(spacing)

        if self.image_files:
            initial_batch_size = min(100, len(self.image_files))
            print(f"Loading initial batch of {initial_batch_size} images")
            self.load_image_batch(0, initial_batch_size)
            self.update_model_with_categories()
            QTimer.singleShot(100, self.load_visible_images)

    def save_classifications(self):
        if not self.npz_file_path:
            print("No npz file loaded")
            return
        try:
            self.save_classifications_json()
            hidden_count = sum(1 for hidden in self.hidden_flags.values() if hidden)
            category_count = len(self.image_categories)
            print(f"Saved classifications to JSON: {self.get_classifications_json_path()}")
            print(f"  - {category_count} image classifications")
            print(f"  - {hidden_count} hidden images")
            self.has_unsaved_changes = False
            self.update_window_title()
            self.cleanup_backup_on_successful_save()
        except Exception as e:
            print(f"Error saving data: {e}")

    def get_classifications_json_path(self):
        if not self.npz_file_path:
            return None
        return self.npz_file_path.parent / "classifications.json"

    def save_classifications_json(self):
        if not self.npz_file_path:
            return
        json_path = self.get_classifications_json_path()
        coco_data = self.build_coco_data()
        with open(str(json_path), 'w', encoding='utf-8') as f:
            json.dump(coco_data, f, indent=2, ensure_ascii=False)
        print(f"Saved COCO-style classifications to {json_path}")
        return str(json_path)

    def load_classifications_json(self, json_path=None):
        self._loaded_reviewer = None
        if json_path is None:
            json_path = self.get_classifications_json_path()
        if not json_path or not json_path.exists():
            print("No classifications JSON file found")
            return False
        try:
            coco = self._io_load_coco(json_path)
            self.image_categories = {}
            self.hidden_flags = {}
            if not self.classes and 'categories' in coco:
                previous_classes = list(self.classes)
                previous_idx = getattr(self, "last_used_class_idx", None)
                adopt_categories(self._classes, coco["categories"])
                self.apply_class_manager(previous_classes, previous_idx)
                self.update_class_info_label()
                self.update_classes_menu()
            id_by_filename = {}
            for img in coco.get('images', []):
                id_by_filename[img['file_name']] = img['id']
                if 'hidden' in img:
                    self.hidden_flags[img['file_name']] = bool(img['hidden'])
            cats = {c['id']: c['name'] for c in coco.get('categories', [])}
            manager = getattr(self, "_classes", None)
            unknown = 0
            for ann in coco.get('annotations', []):
                filename = next((fn for fn, iid in id_by_filename.items() if iid == ann['image_id']), None)
                if not filename:
                    continue
                cname, cid, unresolved = label_from_annotation(ann, cats, manager)
                if unresolved:
                    unknown += 1
                entry = {'class_id': cid, 'class_name': cname}
                label_time = ann.get('time')
                if label_time is not None and str(label_time).strip():
                    entry['time'] = str(label_time).strip()
                self.image_categories[filename] = entry
            self._loaded_reviewer = reviewer_from_coco(coco)
            if unknown:
                bar = self.statusBar() if hasattr(self, "statusBar") else None
                if bar is not None:
                    bar.showMessage(unknown_class_message(unknown))
            print(f"Loaded from JSON: {len(self.image_categories)} classifications, {sum(1 for v in self.hidden_flags.values() if v)} hidden images")
            return True
        except Exception as e:
            print(f"Error loading classifications JSON: {e}")
            return False

    # Adapter to keep imports local where originally used
    def _load_embeddings(self, npz_path):
        from ..clip_encode import load_existing_embeddings
        return load_existing_embeddings(npz_path)

    def _io_load_coco(self, json_path):
        from ..io.classifications import load_coco_json
        return load_coco_json(json_path)