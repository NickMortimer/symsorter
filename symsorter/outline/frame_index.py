"""Lookup of full-size drone frames by original frame stem.

Built from a plain-text (or .gz) file list, indexed by capture time. Files are
only touched at find() time, for the candidates of a single lookup.
"""
from __future__ import annotations

import gzip
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

MIN_FRAME_BYTES = 1_000_000

_TIME_RE = re.compile(r"\d{8}T\d{6}")
_JPEG_EXTS = {".jpg", ".jpeg"}
_JPEG_EOI = b"\xff\xd9"


@dataclass(frozen=True)
class FrameLookup:
    path: Path | None
    status: str  # "ok" | "no_frame" | "ambiguous_frame"


def _usable(path: Path, verify: bool = True) -> int | None:
    """Return the byte size if path is a big, readable, complete JPEG.

    The size and end-of-image checks are cheap; ``verify`` adds a full read
    of the file through PIL, which is slow on the USB RAID.
    """
    try:
        size = path.stat().st_size
        if size < MIN_FRAME_BYTES:
            return None
        with path.open("rb") as f:
            f.seek(max(0, size - 1024))
            if _JPEG_EOI not in f.read():  # truncated copy
                return None
        with Image.open(path) as im:
            im.size  # noqa: B018 - forces header parse
            if verify:
                im.verify()
    except Exception:
        return None
    return size


class FrameIndex:
    def __init__(self, by_time: dict[str, list[Path]], *, verify: bool = True):
        self._by_time = by_time
        self._verify = verify

    @classmethod
    def from_list(cls, path: Path, *, verify: bool = True) -> "FrameIndex":
        path = Path(path)
        opener = gzip.open if path.suffix == ".gz" else open
        by_time: dict[str, list[Path]] = defaultdict(list)
        with opener(path, "rt", errors="replace") as f:
            for line in f:
                line = line.rstrip("\r\n")
                if not line:
                    continue
                name = line.rsplit("/", 1)[-1]
                if name.startswith("._"):
                    continue
                dot = name.rfind(".")
                if dot < 0 or name[dot:].lower() not in _JPEG_EXTS:
                    continue
                m = _TIME_RE.search(name)
                if m:
                    by_time[m.group()].append(Path(line))
        return cls(dict(by_time), verify=verify)

    def _pick(self, candidates: list[Path]) -> FrameLookup | None:
        good = [(p, s) for p in sorted(candidates) if (s := _usable(p, self._verify)) is not None]
        if not good:
            return None
        if len({s for _, s in good}) > 1:
            return FrameLookup(None, "ambiguous_frame")
        return FrameLookup(good[0][0], "ok")

    def find(self, original_stem: str) -> FrameLookup:
        m = _TIME_RE.search(original_stem)
        if not m:
            return FrameLookup(None, "no_frame")
        same_time = self._by_time.get(m.group(), [])
        # Time-only fallback: a camera that fired twice in one second yields frames of
        # the same size, hence the same crop window; the downstream pixel check
        # (thumb_matches_frame) catches a wrong picture.
        exact = [p for p in same_time if original_stem in p.name]
        return (
            self._pick(exact) or self._pick(same_time) or FrameLookup(None, "no_frame")
        )

    def size(self, path: Path) -> tuple[int, int]:
        with Image.open(path) as im:
            return im.size
