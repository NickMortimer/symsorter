from PySide6.QtCore import QObject, QRect, QSize, Qt, QRunnable, Signal
from PySide6.QtGui import QIcon, QImageReader, QPixmap
import os
from typing import Optional

from symsorter.core.cache_manager import Master
from symsorter.outline.overlay import apply_outline_overlay_if_present, is_detection_thumb

MASTER_SIZE = 336  # largest grid size; every smaller size is scaled from this


def build_master(file_path, crop_size) -> Optional[Master]:
    """Decode a frame once into a master of at most MASTER_SIZE px (centre crop in source pixels).

    QImageReader's scaled/clipped decode lets libjpeg skip most of a 40 MP frame.
    """
    reader = QImageReader(str(file_path))
    size = reader.size()
    if not size.isValid():
        return None
    sw, sh = size.width(), size.height()
    crop_xyxy = None
    w, h = sw, sh
    if crop_size is not None and crop_size > 0:
        cw, ch = min(crop_size, sw), min(crop_size, sh)
        x, y = max(0, (sw - crop_size) // 2), max(0, (sh - crop_size) // 2)
        reader.setClipRect(QRect(x, y, cw, ch))
        crop_xyxy = (x, y, x + cw, y + ch)
        w, h = cw, ch
    if max(w, h) > MASTER_SIZE:
        scale = MASTER_SIZE / max(w, h)
        reader.setScaledSize(QSize(max(1, round(w * scale)), max(1, round(h * scale))))
    img = reader.read()
    if img.isNull():
        return None
    return Master(img, sw, sh, crop_xyxy)


def icon_from_master(master: Master, icon_size: int, file_path, overlay: bool) -> QIcon:
    """Scale a master to the grid size (fractions of a millisecond) and draw outlines if asked."""
    img = master.image
    if not (img.width() == icon_size and img.height() == icon_size):
        img = img.scaled(QSize(icon_size, icon_size), Qt.KeepAspectRatio, Qt.SmoothTransformation)
    pm = QPixmap.fromImage(img)
    if overlay:
        pm = apply_outline_overlay_if_present(
            pm, file_path, source_width=master.source_w, source_height=master.source_h,
            outline_only=True, crop_xyxy=master.crop_xyxy,
            judged_only=is_detection_thumb(master.source_w, master.source_h),
        )
    return QIcon(pm)


class WorkerSignals(QObject):
    """Signals for the worker thread"""
    imageLoaded = Signal(int, QIcon)
    error = Signal(str)


class ImageLoadWorker(QRunnable):
    """Worker for loading a single image in thread pool"""
    def __init__(self, index, file_path, icon_size, crop_size, cache_manager=None):
        super().__init__()
        self.index = index
        self.file_path = file_path
        self.icon_size = icon_size
        self.crop_size = crop_size  # None for no crop, or pixel size for center crop
        self.cache_manager = cache_manager  # Reference to main window for cache access
        self.should_stop = False
        self.signals = WorkerSignals()

    def _outline_variant(self):
        if self.cache_manager and getattr(self.cache_manager, "show_outline_overlays", False):
            return "outline"
        return None

    def stop(self):
        """Set stop flag for graceful shutdown"""
        self.should_stop = True

    def run(self):
        """Icon from cache, else from the master (decoded once from disk), then cache it."""
        if self.should_stop:
            return
        try:
            filename = os.path.basename(self.file_path)
            variant = self._outline_variant()
            cm = self.cache_manager
            if cm:
                cached_icon = cm.get_cached_icon(filename, self.icon_size, self.crop_size, variant=variant)
                if cached_icon:
                    self.signals.imageLoaded.emit(self.index, cached_icon)
                    return
            get_master = getattr(cm, "get_master", None)
            master = get_master(filename, self.crop_size) if get_master else None
            if master is None:
                if self.should_stop:
                    return
                if not os.path.exists(self.file_path):
                    self.signals.error.emit(f"File not found: {self.file_path}")
                    return
                master = build_master(self.file_path, self.crop_size)
                if master is None:
                    self.signals.error.emit(f"Failed to load image: {self.file_path}")
                    return
                if cm and hasattr(cm, "put_master"):
                    cm.put_master(filename, self.crop_size, master)
            if self.should_stop:
                return
            icon = icon_from_master(master, self.icon_size, self.file_path, overlay=variant == "outline")
            if cm:
                cm.cache_icon(filename, self.icon_size, self.crop_size, icon, variant=variant)
            self.signals.imageLoaded.emit(self.index, icon)
        except Exception as e:
            self.signals.error.emit(f"Error loading image {self.file_path}: {str(e)}")
