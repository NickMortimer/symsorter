"""Dropcam pick session: stations (a clipboard burst + the sample bursts after it), one pick per burst.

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

from .grouping import (
    DEFAULT_GROUP_REGEX, Group, group_frames, group_stations, is_clipboard_burst, read_frame_classes,
)

PICKS_FILE = "dropcam_picks.json"
CLASSES_FILE = "classifications.json"
VERSION = 4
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
    clipboard_class: str = "clipboard"
    pick_classes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class StationView:
    index: int                      # 1-based, for display
    key: str                        # first clipboard burst number, or "none"
    bursts: tuple[Group, ...]       # in time order, clipboard burst(s) first
    files: tuple[str, ...]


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
    version = data.get("version", 1)
    if version < VERSION:
        os.replace(p, Path(folder) / f"dropcam_picks.v{version}.json")  # older layout: keep, don't use
        return None
    return data


def load_settings(folder: Path) -> Optional[DropcamSettings]:
    data = _read_picks(folder)
    if data is None:
        return None
    return _settings_from(data)


def _settings_from(data: dict) -> DropcamSettings:
    s = data.get("settings", {})
    return DropcamSettings(s.get("group_regex", DEFAULT_GROUP_REGEX), s.get("clipboard_class", "clipboard"),
                           list(s.get("pick_classes", [])))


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
        self._none: list[str] = [x for x in data.get("none_usable", []) if isinstance(x, str)]  # burst ids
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
            settings = _settings_from(data)
        if settings is None:
            names = read_frame_classes(folder / CLASSES_FILE)[0]
            clip = next((n for n in names if "clipboard" in n.lower()), names[0] if names else "")
            settings = DropcamSettings(DEFAULT_GROUP_REGEX, clip, list(names))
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
        self.stations: list[StationView] = [
            StationView(i, key, tuple(bursts), tuple(f for b in bursts for f in b.files))
            for i, (key, bursts) in enumerate(
                group_stations(groups, classes, self.settings.clipboard_class), start=1)]
        self.problems = []
        if self.settings.clipboard_class not in self.class_names:
            self.problems.append(f"Clipboard class '{self.settings.clipboard_class}' not found in classifications.json")
        self.problems += [f"Class '{c}' not found in classifications.json"
                          for c in self.settings.pick_classes if c not in self.class_names]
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
        self._where = {f: (i, b) for i, st in enumerate(self.stations)
                       for b, burst in enumerate(st.bursts) for f in burst.files}
        picks = set(self.settings.pick_classes)
        self._pick: dict[tuple[int, int], dict] = {}
        self._flagged: dict[int, list[str]] = {}
        self.orphans: list[dict] = []
        for p in self._picks:
            loc = self._where.get(p["file"])
            if loc is None:
                self.orphans.append(dict(p))
            elif self._classes.get(p["file"]) in picks:
                self._pick[loc] = p          # one per burst; a later entry wins
            else:
                self._flagged.setdefault(loc[0], []).append(p["file"])

    def class_of(self, file: str) -> Optional[str]:
        return self._classes.get(file)

    def burst_label(self, burst: Group) -> str:
        kinds = {self._classes.get(f, "unsorted") for f in burst.files}
        return f"{burst.key} {kinds.pop() if len(kinds) == 1 else 'mixed'}"

    def _burst(self, i: int, b: int) -> Group:
        return self.stations[i].bursts[b]

    def _burst_id(self, i: int, b: int) -> str:
        return self._burst(i, b).files[0]

    def _is_clip(self, i: int, b: int) -> bool:
        return is_clipboard_burst(self._burst(i, b), self._classes, self.settings.clipboard_class)

    def role(self, i: int, b: int) -> str:
        """'clipboard' for a clipboard burst, else 'sample N' (N counts the station's other bursts)."""
        if self._is_clip(i, b):
            return "clipboard"
        return f"sample {sum(not self._is_clip(i, k) for k in range(b + 1))}"

    def row_label(self, i: int, b: int) -> str:
        role = self.role(i, b)
        label = self.burst_label(self._burst(i, b))
        return label if role == "clipboard" else f"{label} · {role}"

    def burst_of(self, i: int, file: str) -> Optional[int]:
        loc = self._where.get(file)
        return loc[1] if loc and loc[0] == i else None

    def sample_files(self, i: int, b: int) -> tuple[str, ...]:
        """Frames of burst b that can be picked (their class is a pick class)."""
        picks = set(self.settings.pick_classes)
        return tuple(f for f in self._burst(i, b).files if self._classes.get(f) in picks)

    def needed(self, i: int) -> list[int]:
        return [b for b in range(len(self.stations[i].bursts)) if self.sample_files(i, b)]

    def _valid(self, i: int, b: int) -> Optional[dict]:
        p = self._pick.get((i, b))
        return p if p and p["file"] not in self._knocked else None

    def pick_of(self, i: int, b: int) -> Optional[str]:
        p = self._valid(i, b)
        return p["file"] if p else None

    def is_auto(self, i: int, b: int) -> bool:
        p = self._valid(i, b)
        return bool(p and p.get("auto"))

    def flagged(self, i: int) -> list[str]:
        return list(self._flagged.get(i, []))

    def none_usable(self, i: int, b: int) -> bool:
        return self._burst_id(i, b) in self._none

    def knocked_out(self, file: str) -> bool:
        return file in self._knocked

    def _resolved(self, i: int, b: int) -> bool:
        return self.pick_of(i, b) is not None or self.none_usable(i, b)

    def next_unresolved(self, i: int) -> Optional[int]:
        return next((b for b in self.needed(i) if not self._resolved(i, b)), None)

    def status(self, i: int) -> str:
        need = self.needed(i)
        if not need:
            return "unreviewed" if any(f not in self._classes for f in self.stations[i].files) else "done"
        done = sum(self._resolved(i, b) for b in need)
        return "done" if done == len(need) else ("partial" if done else "unreviewed")

    def done_count(self) -> int:
        return sum(self.status(i) == "done" for i in range(len(self.stations)))

    def suggestion(self, i: int, b: int, scores: dict) -> Optional[str]:
        return _sharpest([f for f in self.sample_files(i, b) if f not in self._knocked], scores)

    # ---- actions -----------------------------------------------------------
    def _burst_for_pick(self, i: int, file: str) -> int:
        b = self.burst_of(i, file)
        c = self._classes.get(file)
        if b is None or c not in self.settings.pick_classes:
            what = "unsorted" if c is None else f"'{c}'"
            where = "" if b is not None else " in this station"
            raise NotPickable(f"{file} is {what}{where}, not a frame picked here")
        return b

    def _set_pick(self, i: int, b: int, file: Optional[str], auto: bool = False) -> None:
        burst = set(self._burst(i, b).files)
        self._picks = [p for p in self._picks if p["file"] not in burst]
        if file is not None:
            self._picks.append({"file": file, "auto": auto, "by": self.user,
                                "at": datetime.now().isoformat(timespec="seconds")})
            bid = self._burst_id(i, b)
            if bid in self._none:
                self._none.remove(bid)
        self._derive()

    @_transaction
    def pick(self, i: int, file: str) -> None:
        b = self._burst_for_pick(i, file)
        if file in self._knocked:
            raise NotPickable(f"{file} is knocked out; press U to bring it back first")
        self._set_pick(i, b, file)
        self.save()

    def _knock(self, i: int, files: list[str]) -> Optional[str]:
        self._knocked.update(files)
        self._picks = [p for p in self._picks if p["file"] not in set(files)]
        self._derive()
        auto = None
        for b in sorted({self.burst_of(i, f) for f in files}):
            if (i, b) not in self._pick:
                left = [f for f in self.sample_files(i, b) if f not in self._knocked]
                if len(left) == 1:
                    self._set_pick(i, b, left[0], auto=True)
                    auto = left[0]
        self.save()
        return auto

    @_transaction
    def knock_out(self, i: int, file: str) -> Optional[str]:
        self._burst_for_pick(i, file)
        return self._knock(i, [file])

    @_transaction
    def knock_out_burst(self, i: int, b: int) -> Optional[str]:
        files = list(self.sample_files(i, b))
        if not files:
            raise NotPickable(f"Burst {self._burst(i, b).key} has no frames of a class picked here")
        return self._knock(i, files)

    @_transaction
    def unknock(self, i: int, file: str) -> None:
        self._knocked.discard(file)
        b = self.burst_of(i, file)
        if b is not None and self.is_auto(i, b):
            self._set_pick(i, b, None)
        self._derive()
        self.save()

    @_transaction
    def mark_none_usable(self, i: int, b: int) -> None:
        self._set_pick(i, b, None)
        bid = self._burst_id(i, b)
        if bid not in self._none:
            self._none.append(bid)
        self.save()

    @_transaction
    def clear(self, i: int, b: int) -> None:
        self._set_pick(i, b, None)
        bid = self._burst_id(i, b)
        if bid in self._none:
            self._none.remove(bid)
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
