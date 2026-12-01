"""Export Dropcam picks: one CSV row per burst (clipboard burst and samples), and optionally
copies of the picked frames."""
from __future__ import annotations

import csv
import shutil
from pathlib import Path

from PIL import Image

from .session import DropcamSession
from .sharpness import SharpnessCache, sharpness

CSV_FILE = "dropcam_picks.csv"
BEST_DIR = "best_frames"
COLUMNS = ["station_index", "clipboard_burst", "burst", "role", "status", "class", "file", "sharpness",
           "capture_time"]


def csv_columns() -> list[str]:
    return list(COLUMNS)


def capture_time(path: Path) -> str:
    """EXIF DateTimeOriginal (falls back to DateTime); "" when absent or unreadable."""
    try:
        with Image.open(path) as im:
            ex = im.getexif()
            return str(ex.get_ifd(0x8769).get(36867) or ex.get(306) or "")
    except Exception:  # noqa: BLE001
        return ""


def _burst_status(session: DropcamSession, i: int, b: int) -> str:
    if b not in session.needed(i):
        return "nothing_to_pick"
    if session.pick_of(i, b):
        return "picked"
    if session.none_usable(i, b):
        return "none_usable"
    return "missing"


def export_picks(session: DropcamSession, cache: SharpnessCache, *,
                 copy_frames: bool = False) -> tuple[Path, int]:
    folder = session.folder
    picked = [f for i, st in enumerate(session.stations) for b in range(len(st.bursts))
              if (f := session.pick_of(i, b))]
    for f in cache.missing(picked):
        cache.set(f, sharpness(folder / f))
    cache.save()

    rows, copies = [], []
    for i, st in enumerate(session.stations):
        for b, burst in enumerate(st.bursts):
            f = session.pick_of(i, b) or ""
            role = session.role(i, b)
            score = cache.scores.get(f) if f else None
            rows.append({"station_index": st.index, "clipboard_burst": st.key, "burst": burst.key,
                         "role": role, "status": _burst_status(session, i, b),
                         "class": session.class_of(f) if f else "", "file": f,
                         "sharpness": "" if score is None else f"{score:.2f}",
                         "capture_time": capture_time(folder / f) if f else ""})
            if copy_frames and f:
                copies.append((f, f"S{st.index:02d}_{burst.key}_{role.replace(' ', '')}__{f}"))

    path = folder / CSV_FILE
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    if copies:
        out = folder / BEST_DIR
        out.mkdir(exist_ok=True)
        for src, dst in copies:
            shutil.copy2(folder / src, out / dst)
    return path, len(copies)
