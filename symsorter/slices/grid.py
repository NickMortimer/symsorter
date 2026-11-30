"""Qt-free grid search over a slice: fixed overlapping tiles and which ones were seen."""
from __future__ import annotations

import math
from typing import List, Optional, Set, Tuple

TILE_PX = 224
OVERLAP_PX = 24


def tile_offsets(size: int, tile: int = TILE_PX, overlap: int = OVERLAP_PX) -> List[int]:
    """Tile starts along one axis: first at 0, last flush with ``size``, overlap >= ``overlap``."""
    if size <= tile:
        return [0]
    n = math.ceil((size - tile) / (tile - overlap)) + 1
    return [round(k * (size - tile) / (n - 1)) for k in range(n)]


def grid_tiles(size: int, tile: int = TILE_PX,
               overlap: int = OVERLAP_PX) -> List[Tuple[int, int, int, int]]:
    """(left, top, right, bottom) relative to the slice origin, in reading order."""
    t = min(tile, size)
    offs = tile_offsets(size, tile, overlap)
    return [(x, y, x + t, y + t) for y in offs for x in offs]


class GridSearch:
    """Current tile (None = whole slice) and the set of tiles seen so far."""

    def __init__(self, size: int, tile: int = TILE_PX, overlap: int = OVERLAP_PX) -> None:
        self.tiles = grid_tiles(size, tile, overlap)
        self.current: Optional[int] = None  # start on the whole slice; Tab -> tile 0
        self.seen: Set[int] = set()
        self._last = 0

    @property
    def count_seen(self) -> int:
        return len(self.seen)

    @property
    def done(self) -> bool:
        return len(self.seen) == len(self.tiles)

    def step(self, d: int) -> None:
        """Move d tiles; the whole-slice view sits between the last tile and the first."""
        n = len(self.tiles)
        pos = n if self.current is None else self.current
        pos = (pos + d) % (n + 1)
        self.current = None if pos == n else pos
        if self.current is not None:
            self._last = self.current

    def toggle_overview(self) -> None:
        if self.current is None:
            self.current = self._last
        else:
            self._last, self.current = self.current, None

    def mark_seen(self) -> None:
        if self.current is not None:
            self.seen.add(self.current)
