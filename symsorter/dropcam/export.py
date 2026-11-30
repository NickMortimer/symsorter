"""Export Dropcam picks: one CSV row per station with a column set per pick class, and optionally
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
_PER_CLASS = ("status", "file", "sharpness", "capture_time")


def csv_columns(pick_classes: list[str]) -> list[str]:
    return ["station_index", "clipboard_burst", "status"] + [f"{c}_{k}" for c in pick_classes for k in _PER_CLASS]


def capture_time(path: Path) -> str:
    """EXIF DateTimeOriginal (falls back to DateTime); "" when absent or unreadable."""
    try:
        with Image.open(path) as im:
            ex = im.getexif()
            return str(ex.get_ifd(0x8769).get(36867) or ex.get(306) or "")
    except Exception:  # noqa: BLE001
        return ""


def _class_status(session: DropcamSession, i: int, cls: str) -> str:
    if cls not in session.pick_classes_in(i):
        return "absent"
    if session.pick_of(i, cls):
        return "picked"
    if session.none_usable(i, cls):
        return "none_usable"
    return "missing"


def export_picks(session: DropcamSession, cache: SharpnessCache, *,
                 copy_frames: bool = False) -> tuple[Path, int]:
    folder = session.folder
    classes = list(session.settings.pick_classes)
    picked = [f for i in range(len(session.stations)) for c in classes if (f := session.pick_of(i, c))]
    for f in cache.missing(picked):
        cache.set(f, sharpness(folder / f))
    cache.save()

    rows, copies = [], []
    for i, st in enumerate(session.stations):
        row = {"station_index": st.index, "clipboard_burst": st.key, "status": session.status(i)}
        for c in classes:
            f = session.pick_of(i, c) or ""
            score = cache.scores.get(f) if f else None
            row.update({f"{c}_status": _class_status(session, i, c), f"{c}_file": f,
                        f"{c}_sharpness": "" if score is None else f"{score:.2f}",
                        f"{c}_capture_time": capture_time(folder / f) if f else ""})
            if copy_frames and f:
                copies.append((f, f"S{st.index:02d}_g{st.key}__{c}__{f}"))
        rows.append(row)

    path = folder / CSV_FILE
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_columns(classes))
        w.writeheader()
        w.writerows(rows)
    if copies:
        out = folder / BEST_DIR
        out.mkdir(exist_ok=True)
        for src, dst in copies:
            shutil.copy2(folder / src, out / dst)
    return path, len(copies)
