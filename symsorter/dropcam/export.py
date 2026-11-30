"""Export Dropcam picks: one CSV row per station, optionally the best frames + station photos."""
from __future__ import annotations

import csv
import shutil
from pathlib import Path

from PIL import Image

from .session import DropcamSession
from .sharpness import SharpnessCache, sharpness

CSV_FILE = "dropcam_picks.csv"
BEST_DIR = "best_frames"
CSV_COLUMNS = ["station_index", "clipboard_group", "clipboard_file", "status", "best_file",
               "best_group", "sharpness", "capture_time", "station_photo"]


def capture_time(path: Path) -> str:
    """EXIF DateTimeOriginal (falls back to DateTime); "" when absent or unreadable."""
    try:
        with Image.open(path) as im:
            ex = im.getexif()
            return str(ex.get_ifd(0x8769).get(36867) or ex.get(306) or "")
    except Exception:  # noqa: BLE001
        return ""


def export_picks(session: DropcamSession, cache: SharpnessCache, *,
                 copy_frames: bool = False) -> tuple[Path, int]:
    folder = session.folder
    need = []
    for i, st in enumerate(session.stations):
        need += list(st.clipboard_files)
        if session.pick_of(i):
            need.append(session.pick_of(i))
    for f in cache.missing(need):
        cache.set(f, sharpness(folder / f))
    cache.save()

    rows, copies = [], []
    for i, st in enumerate(session.stations):
        best = session.pick_of(i) or ""
        photo = session.photo(i, cache.scores) or ""
        group = next((g.key for g in st.groups if best in g.files), "") if best else ""
        score = cache.scores.get(best) if best else None
        rows.append({
            "station_index": st.index, "clipboard_group": st.key, "clipboard_file": photo,
            "status": session.status(i), "best_file": best, "best_group": group,
            "sharpness": "" if score is None else f"{score:.2f}",
            "capture_time": capture_time(folder / best) if best else "", "station_photo": photo,
        })
        if copy_frames and best:
            prefix = f"S{st.index:02d}_g{st.key}__"
            copies.append((best, prefix + best))
            if photo:
                copies.append((photo, prefix + "clipboard" + Path(photo).suffix))

    path = folder / CSV_FILE
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    if copies:
        out = folder / BEST_DIR
        out.mkdir(exist_ok=True)
        for src, dst in copies:
            shutil.copy2(folder / src, out / dst)
    return path, len(copies)
