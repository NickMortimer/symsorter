"""Dropcam pick session: one group (regex group number) at a time, one pick per class.

Picks are stored by filename; their group and class are derived on every (re)load from the
saved sorting, so re-sorting moves them. ``classifications.json`` is only read.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from .grouping import DEFAULT_GROUP_REGEX, group_frames, read_frame_classes

PICKS_FILE = "dropcam_picks.json"
V1_BACKUP = "dropcam_picks.v1.json"
CLASSES_FILE = "classifications.json"
VERSION = 2
_SIDECAR_PREFIXES = ("dropcam_",)
_SIDECAR_SUFFIXES = (".npz",)
_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".dng")


class NoClassifications(Exception):
    pass


class PicksFileError(Exception):
    pass


class NotPickable(Exception):
    pass


@dataclass
class DropcamSettings:
    group_regex: str = DEFAULT_GROUP_REGEX
    pick_classes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class GroupView:
    index: int                      # 1-based, for display
    key: str                        # regex group number (rollover duplicates get -2, -3)
    files: tuple[str, ...]
    rows: dict                      # class -> frames, pick classes first (settings order)
    unsorted: tuple[str, ...]


def _read_picks(folder: Path) -> Optional[dict]:
    p = Path(folder) / PICKS_FILE
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("not a JSON object")
    except (OSError, ValueError) as e:
        raise PicksFileError(f"Can't read {p}: {e}. Fix or move it aside; it was not changed.") from e
    if data.get("version", 1) < VERSION:
        os.replace(p, Path(folder) / V1_BACKUP)   # old station-based picks: keep, don't use
        return None
    return data


def load_settings(folder: Path) -> Optional[DropcamSettings]:
    data = _read_picks(folder)
    if data is None:
        return None
    s = data.get("settings", {})
    return DropcamSettings(s.get("group_regex", DEFAULT_GROUP_REGEX), list(s.get("pick_classes", [])))


def _is_sidecar(name: str) -> bool:
    return name == CLASSES_FILE or name.startswith(_SIDECAR_PREFIXES) or name.endswith(_SIDECAR_SUFFIXES)


def _transaction(method):
    """Run a mutating action; if saving fails, restore the previous state and re-raise."""
    def wrapper(self, *args, **kwargs):
        snap = (list(self._picks), list(self._none), set(self._knocked))
        try:
            return method(self, *args, **kwargs)
        except OSError:
            self._picks, self._none, self._knocked = snap
            self._derive()
            raise
    wrapper.__name__ = method.__name__
    wrapper.__doc__ = method.__doc__
    return wrapper


class DropcamSession:
    def __init__(self, folder: Path, settings: DropcamSettings, data: dict, user: str = "") -> None:
        self.folder = Path(folder)
        self.settings = settings
        self.user = user
        self._picks: list[dict] = list(data.get("picks", []))
        self._none: list[list[str]] = [list(x) for x in data.get("none_usable", [])]
        self._knocked: set[str] = set(data.get("knocked_out", []))
        self.reload()

    # ---- opening / loading -------------------------------------------------
    @classmethod
    def open(cls, folder: Path, settings: Optional[DropcamSettings] = None, user: str = "") -> "DropcamSession":
        folder = Path(folder)
        if not (folder / CLASSES_FILE).exists():
            raise NoClassifications("Sort the folder and save in the main window first (no classifications.json).")
        data = _read_picks(folder)
        given = settings is not None
        if settings is None and data is not None:
            s = data.get("settings", {})
            settings = DropcamSettings(s.get("group_regex", DEFAULT_GROUP_REGEX), list(s.get("pick_classes", [])))
        if settings is None:
            settings = DropcamSettings(DEFAULT_GROUP_REGEX, list(read_frame_classes(folder / CLASSES_FILE)[0]))
        sess = cls(folder, settings, data or {}, user)
        if given:
            sess.save()
        return sess

    def reload(self) -> None:
        cpath = self.folder / CLASSES_FILE
        self.class_names, classes = read_frame_classes(cpath)
        self._mtime = cpath.stat().st_mtime
        self._classes = classes
        names = sorted(p.name for p in self.folder.iterdir()
                       if p.is_file() and not p.name.startswith(".") and not _is_sidecar(p.name))
        groups, ignored = group_frames(names, self.settings.group_regex)
        self.ignored = [n for n in ignored if n.lower().endswith(_IMAGE_SUFFIXES)]
        self.unsorted = sum(1 for g in groups for f in g.files if f not in classes)
        picks = list(self.settings.pick_classes)
        order = picks + [c for c in self.class_names if c not in picks]
        seen: dict[str, int] = {}
        self.groups: list[GroupView] = []
        for i, g in enumerate(groups, start=1):
            seen[g.key] = seen.get(g.key, 0) + 1
            key = g.key if seen[g.key] == 1 else f"{g.key}-{seen[g.key]}"
            rows = {}
            for c in order:
                fs = tuple(f for f in g.files if classes.get(f) == c)
                if fs:
                    rows[c] = fs
            unsorted = tuple(f for f in g.files if f not in classes)
            self.groups.append(GroupView(i, key, g.files, rows, unsorted))
        self.problems = [f"Class '{c}' not found in classifications.json"
                         for c in picks if c not in self.class_names]
        self._derive()

    def reload_if_changed(self) -> bool:
        try:
            mtime = (self.folder / CLASSES_FILE).stat().st_mtime
        except OSError:
            return False
        if mtime == self._mtime:
            return False
        self.reload()
        return True

    def apply_settings(self, settings: DropcamSettings) -> None:
        old = self.settings
        self.settings = settings
        self.reload()
        try:
            self.save()
        except OSError:
            self.settings = old
            self.reload()
            raise

    # ---- derived state -----------------------------------------------------
    def _derive(self) -> None:
        where = {f: i for i, g in enumerate(self.groups) for f in g.files}
        picks = set(self.settings.pick_classes)
        self._bucket: dict[tuple[int, str], list[dict]] = {}
        self._flagged: dict[int, list[str]] = {}
        self.orphans: list[dict] = []
        for p in self._picks:
            i = where.get(p["file"])
            if i is None:
                self.orphans.append(dict(p))
                continue
            c = self._classes.get(p["file"])
            if c in picks:
                self._bucket.setdefault((i, c), []).append(p)
            else:
                self._flagged.setdefault(i, []).append(p["file"])

    def class_of(self, file: str) -> Optional[str]:
        return self._classes.get(file)

    def pick_classes_in(self, i: int) -> list[str]:
        picks = self.settings.pick_classes
        return [c for c in self.groups[i].rows if c in picks]

    def _valid(self, i: int, cls: str) -> Optional[dict]:
        b = self._bucket.get((i, cls), [])
        if len(b) == 1 and b[0]["file"] not in self._knocked:
            return b[0]
        return None

    def pick_of(self, i: int, cls: str) -> Optional[str]:
        p = self._valid(i, cls)
        return p["file"] if p else None

    def is_auto(self, i: int, cls: str) -> bool:
        p = self._valid(i, cls)
        return bool(p and p.get("auto"))

    def conflicts(self, i: int, cls: str) -> list[str]:
        b = self._bucket.get((i, cls), [])
        return [p["file"] for p in b] if len(b) > 1 else []

    def flagged(self, i: int) -> list[str]:
        return list(self._flagged.get(i, []))

    def none_usable(self, i: int, cls: str) -> bool:
        return [self.groups[i].key, cls] in self._none

    def knocked_out(self, file: str) -> bool:
        return file in self._knocked

    def _resolved(self, i: int, cls: str) -> bool:
        return self.pick_of(i, cls) is not None or self.none_usable(i, cls)

    def next_unresolved(self, i: int) -> Optional[str]:
        return next((c for c in self.pick_classes_in(i) if not self._resolved(i, c)), None)

    def status(self, i: int) -> str:
        need = self.pick_classes_in(i)
        if not need:
            return "unreviewed" if self.groups[i].unsorted else "done"
        done = sum(self._resolved(i, c) for c in need)
        return "done" if done == len(need) else ("partial" if done else "unreviewed")

    def done_count(self) -> int:
        return sum(self.status(i) == "done" for i in range(len(self.groups)))

    def suggestion(self, i: int, cls: str, scores: dict) -> Optional[str]:
        row = [f for f in self.groups[i].rows.get(cls, ()) if f not in self._knocked]
        return _sharpest(row, scores)

    # ---- actions -----------------------------------------------------------
    def _row_of(self, i: int, file: str) -> str:
        c = self._classes.get(file)
        if file not in self.groups[i].files or c not in self.settings.pick_classes:
            what = "unsorted" if c is None else f"'{c}'"
            raise NotPickable(f"{file} is {what}, not a class picked here")
        return c

    def _set_pick(self, i: int, cls: str, file: Optional[str], auto: bool = False) -> None:
        row = set(self.groups[i].rows.get(cls, ()))
        self._picks = [p for p in self._picks if p["file"] not in row]
        if file is not None:
            self._picks.append({"file": file, "auto": auto, "by": self.user,
                                "at": datetime.now().isoformat(timespec="seconds")})
            key = [self.groups[i].key, cls]
            if key in self._none:
                self._none.remove(key)
        self._derive()

    @_transaction
    def pick(self, i: int, file: str) -> None:
        cls = self._row_of(i, file)
        if file in self._knocked:
            raise NotPickable(f"{file} is knocked out; press U to bring it back first")
        self._set_pick(i, cls, file)
        self.save()

    @_transaction
    def knock_out(self, i: int, file: str) -> Optional[str]:
        cls = self._row_of(i, file)
        self._knocked.add(file)
        self._picks = [p for p in self._picks if p["file"] != file]
        self._derive()
        auto = None
        if not self._bucket.get((i, cls)):
            left = [f for f in self.groups[i].rows[cls] if f not in self._knocked]
            if len(left) == 1:
                self._set_pick(i, cls, left[0], auto=True)
                auto = left[0]
        self.save()
        return auto

    @_transaction
    def unknock(self, i: int, file: str) -> None:
        self._knocked.discard(file)
        cls = self._classes.get(file)
        if cls and self.is_auto(i, cls):
            self._set_pick(i, cls, None)
        self._derive()
        self.save()

    @_transaction
    def mark_none_usable(self, i: int, cls: str) -> None:
        self._set_pick(i, cls, None)
        key = [self.groups[i].key, cls]
        if key not in self._none:
            self._none.append(key)
        self.save()

    @_transaction
    def clear(self, i: int, cls: str) -> None:
        self._set_pick(i, cls, None)
        key = [self.groups[i].key, cls]
        if key in self._none:
            self._none.remove(key)
        self.save()

    # ---- persistence -------------------------------------------------------
    def save(self) -> None:
        data = {"version": VERSION, "settings": asdict(self.settings), "picks": self._picks,
                "none_usable": self._none, "knocked_out": sorted(self._knocked)}
        path = self.folder / PICKS_FILE
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp, path)


def _sharpest(files, scores: dict) -> Optional[str]:
    files = list(files)
    if not files:
        return None
    scored = [(scores.get(f), n) for n, f in enumerate(files)]
    best = max((s for s in scored if s[0] is not None), key=lambda s: (s[0], -s[1]), default=None)
    return files[best[1]] if best else files[0]
