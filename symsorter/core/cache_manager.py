"""Thumbnail cache: one master image per (file, crop) plus icons for the current grid size.

Masters are decoded once (at most MASTER_SIZE px, see image_worker) and every grid size is
derived from them, so a thumbnail-size change never goes back to disk. Everything shares one
least-recently-used byte budget. Workers call in from the thread pool, so all access is locked.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional

from PySide6.QtGui import QIcon, QImage

DEFAULT_MAX_BYTES = 1 << 30  # 1 GB


@dataclass
class Master:
    image: QImage
    source_w: int
    source_h: int
    crop_xyxy: Optional[tuple]

    @property
    def nbytes(self) -> int:
        return int(self.image.sizeInBytes())


class CacheManager:
    def __init__(self, max_cache_size: int = 8000, max_raw_cache_size: int = 1000,
                 max_bytes: int = DEFAULT_MAX_BYTES):
        self.max_cache_size = max_cache_size          # cap on icon count (kept for compatibility)
        self.max_raw_cache_size = max_raw_cache_size  # unused: masters replace the raw cache
        self.max_bytes = max_bytes
        self.image_cache: "OrderedDict[tuple, QIcon]" = OrderedDict()   # (fn, size, crop, variant)
        self.master_cache: "OrderedDict[tuple, Master]" = OrderedDict()  # (fn, crop)
        self.raw_image_cache: dict = {}               # legacy; always empty
        self._lru: "OrderedDict[tuple, int]" = OrderedDict()             # tagged key -> bytes
        self.bytes_used = 0
        self._lock = threading.RLock()

    # ---- keys ---------------------------------------------------------------
    def get_cache_key(self, filename, icon_size, crop_size, variant=None):
        return (filename, icon_size, crop_size, variant)

    # ---- internal LRU -------------------------------------------------------
    def _touch(self, tag: tuple) -> None:
        if tag in self._lru:
            self._lru.move_to_end(tag)

    def _add(self, tag: tuple, nbytes: int) -> None:
        if tag in self._lru:
            self.bytes_used -= self._lru.pop(tag)
        self._lru[tag] = nbytes
        self.bytes_used += nbytes
        self._evict()

    def _remove(self, tag: tuple) -> None:
        nbytes = self._lru.pop(tag, None)
        if nbytes is not None:
            self.bytes_used -= nbytes
        if tag[0] == "icon":
            self.image_cache.pop(tag[1:], None)
        else:
            self.master_cache.pop(tag[1:], None)

    def _evict(self) -> None:
        while self._lru and (self.bytes_used > self.max_bytes or len(self.image_cache) > self.max_cache_size):
            if len(self._lru) == 1:
                break  # never evict the entry just added
            self._remove(next(iter(self._lru)))

    # ---- icons --------------------------------------------------------------
    def get_cached_icon(self, filename, icon_size, crop_size, variant=None):
        key = self.get_cache_key(filename, icon_size, crop_size, variant)
        with self._lock:
            icon = self.image_cache.get(key)
            if icon is not None:
                self._touch(("icon",) + key)
            return icon

    def cache_icon(self, filename, icon_size, crop_size, icon: QIcon, variant=None,
                   nbytes: Optional[int] = None):
        key = self.get_cache_key(filename, icon_size, crop_size, variant)
        if nbytes is None:
            nbytes = int(icon_size) * int(icon_size) * 4
        with self._lock:
            self.image_cache[key] = icon
            self._add(("icon",) + key, nbytes)

    def clear_icons(self) -> None:
        """Drop derived icons (size/crop/overlay changed); masters stay."""
        with self._lock:
            for key in list(self.image_cache):
                self._remove(("icon",) + key)

    def drop_file_icons(self, filename) -> None:
        with self._lock:
            for key in [k for k in self.image_cache if k[0] == filename]:
                self._remove(("icon",) + key)

    # ---- masters ------------------------------------------------------------
    def get_master(self, filename, crop_size) -> Optional[Master]:
        key = (filename, crop_size)
        with self._lock:
            m = self.master_cache.get(key)
            if m is not None:
                self._touch(("master",) + key)
            return m

    def put_master(self, filename, crop_size, master: Master) -> None:
        key = (filename, crop_size)
        with self._lock:
            self.master_cache[key] = master
            self._add(("master",) + key, master.nbytes)

    # ---- legacy raw-cache API (masters replace it) --------------------------
    def get_cached_raw_image(self, filename):
        return None

    def cache_raw_image(self, filename, pixmap) -> None:
        return None

    def clear(self) -> None:
        with self._lock:
            self.image_cache.clear()
            self.master_cache.clear()
            self.raw_image_cache.clear()
            self._lru.clear()
            self.bytes_used = 0
