"""Blur score for frames (variance of the Laplacian) with a per-folder cache.

Frames are 40 MP, so decoding uses Pillow's JPEG draft mode (DCT scaling) to a reduced size.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
from PIL import Image

SHARPNESS_FILE = "dropcam_sharpness.json"


def _open_reduced(path: Path, mode: str, max_side: int) -> Image.Image:
    with Image.open(path) as im:
        im.draft(mode, (max_side, max_side))
        out = im.convert(mode)
    out.thumbnail((max_side, max_side))
    return out


def sharpness(path: Path, max_side: int = 1024) -> Optional[float]:
    try:
        a = np.asarray(_open_reduced(Path(path), "L", max_side), dtype=np.float32)
    except Exception:  # noqa: BLE001 - corrupt/missing frames score None
        return None
    if a.shape[0] < 3 or a.shape[1] < 3:
        return None
    lap = (a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:] - 4 * a[1:-1, 1:-1])
    return float(lap.var())


def load_thumbnail(path: Path, size: int) -> Optional[Image.Image]:
    try:
        return _open_reduced(Path(path), "RGB", size)
    except Exception:  # noqa: BLE001
        return None


class SharpnessCache:
    def __init__(self, folder: Path, entries: dict) -> None:
        self.folder = Path(folder)
        self._entries = entries
        self.scores: dict[str, Optional[float]] = {}
        for name, e in entries.items():
            if self._mtime(name) == e.get("mtime"):
                self.scores[name] = e.get("score")

    def _mtime(self, name: str) -> Optional[float]:
        try:
            return (self.folder / name).stat().st_mtime
        except OSError:
            return None

    @classmethod
    def load(cls, folder: Path) -> "SharpnessCache":
        try:
            data = json.loads((Path(folder) / SHARPNESS_FILE).read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                data = {}
        except (OSError, ValueError):
            data = {}
        return cls(folder, data)

    def missing(self, files: Iterable[str]) -> list[str]:
        return [f for f in files if f not in self.scores]

    def set(self, file: str, score: Optional[float]) -> None:
        self.scores[file] = score
        self._entries[file] = {"mtime": self._mtime(file), "score": score}

    def save(self) -> None:
        path = self.folder / SHARPNESS_FILE
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._entries), encoding="utf-8")
        os.replace(tmp, path)
