"""Dropcam pick session: stations from the saved sorting, picks stored by filename.

Status is derived on every (re)load, so picks follow their frames when Nick re-sorts and moves
station boundaries. ``classifications.json`` is only read.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from .grouping import DEFAULT_GROUP_REGEX, Station, build_stations, group_frames, read_frame_classes

PICKS_FILE = "dropcam_picks.json"
CLASSES_FILE = "classifications.json"
_SIDECARS = (CLASSES_FILE,)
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
    clipboard_class: str = ""
    pickable_classes: list[str] = field(default_factory=list)


def guess_settings(class_names: list[str]) -> DropcamSettings:
    clip = next((n for n in class_names if "clipboard" in n.lower()), "")
    return DropcamSettings(DEFAULT_GROUP_REGEX, clip, [n for n in class_names if "bottom" in n.lower()])


def _read_picks(folder: Path) -> Optional[dict]:
    p = Path(folder) / PICKS_FILE
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("not a JSON object")
        return data
    except (OSError, ValueError) as e:
        raise PicksFileError(f"Can't read {p}: {e}. Fix or move it aside; it was not changed.") from e


def load_settings(folder: Path) -> Optional[DropcamSettings]:
    data = _read_picks(folder)
    if data is None:
        return None
    s = data.get("settings", {})
    return DropcamSettings(s.get("group_regex", DEFAULT_GROUP_REGEX), s.get("clipboard_class", ""),
                           list(s.get("pickable_classes", [])))


def _is_sidecar(name: str) -> bool:
    return (name in _SIDECARS or name.startswith(_SIDECAR_PREFIXES) or name.endswith(_SIDECAR_SUFFIXES))


def _transaction(method):
    """Run a mutating action; if saving fails, restore the previous state and re-raise."""
    def wrapper(self, *args, **kwargs):
        snap = (list(self._picks), list(self._no_usable), dict(self._photos), set(self._knocked))
        try:
            return method(self, *args, **kwargs)
        except OSError:
            self._picks, self._no_usable, self._photos, self._knocked = snap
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
        self._no_usable: list[str] = list(data.get("no_usable", []))
        self._photos: dict[str, str] = dict(data.get("photos", {}))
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
        if settings is None:
            settings = load_settings(folder) if data is not None else None
        if settings is None:
            settings = guess_settings(read_frame_classes(folder / CLASSES_FILE)[0])
        sess = cls(folder, settings, data or {}, user)
        if given:
            sess.save()
        return sess

    def reload(self) -> None:
        cpath = self.folder / CLASSES_FILE
        self._mtime = cpath.stat().st_mtime
        self.class_names, classes = read_frame_classes(cpath)
        names = sorted(p.name for p in self.folder.iterdir()
                       if p.is_file() and not p.name.startswith(".") and not _is_sidecar(p.name))
        groups, ignored = group_frames(names, self.settings.group_regex)
        self.ignored = [n for n in ignored if n.lower().endswith(_IMAGE_SUFFIXES)]
        self.unsorted = sum(1 for g in groups for f in g.files if f not in classes)
        s = self.settings
        self.stations: list[Station] = build_stations(groups, classes, s.clipboard_class, set(s.pickable_classes))
        self.problems = []
        if s.clipboard_class not in self.class_names:
            self.problems.append(f"Clipboard class '{s.clipboard_class}' not found in classifications.json")
        for c in s.pickable_classes:
            if c not in self.class_names:
                self.problems.append(f"Bottom class '{c}' not found in classifications.json")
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
    def _frames(self, st: Station) -> set[str]:
        return set(st.clipboard_files) | {f for g in st.groups for f in g.files}

    def _derive(self) -> None:
        where = {}
        for i, st in enumerate(self.stations):
            for f in self._frames(st):
                where[f] = i
        self._station_picks: list[list[dict]] = [[] for _ in self.stations]
        self.orphans: list[dict] = []
        for p in self._picks:
            i = where.get(p["file"])
            if i is None:
                self.orphans.append({"kind": "pick", **p})
            else:
                self._station_picks[i].append(p)
        keys = {st.key for st in self.stations}
        self.orphans += [{"kind": "no_usable", "station": k} for k in self._no_usable if k not in keys]
        self.orphans += [{"kind": "photo", "station": k, "file": f} for k, f in self._photos.items() if k not in keys]

    def _valid_pick(self, i: int) -> Optional[dict]:
        ps = self._station_picks[i]
        if len(ps) == 1 and ps[0]["file"] in self.stations[i].pickable and ps[0]["file"] not in self._knocked:
            return ps[0]
        return None

    def status(self, i: int) -> str:
        if self._valid_pick(i):
            return "picked"
        if not self._station_picks[i] and self.stations[i].key in self._no_usable:
            return "no_usable"
        return "unreviewed"

    def pick_of(self, i: int) -> Optional[str]:
        p = self._valid_pick(i)
        return p["file"] if p else None

    def is_auto(self, i: int) -> bool:
        p = self._valid_pick(i)
        return bool(p and p.get("auto"))

    def conflicts(self, i: int) -> list[str]:
        ps = self._station_picks[i]
        return [p["file"] for p in ps] if len(ps) > 1 else []

    def flagged(self, i: int) -> list[str]:
        ps = self._station_picks[i]
        if len(ps) == 1 and self._valid_pick(i) is None:
            return [ps[0]["file"]]
        return []

    def knocked_out(self, file: str) -> bool:
        return file in self._knocked

    def done_count(self) -> int:
        return sum(self.status(i) != "unreviewed" for i in range(len(self.stations)))

    # ---- actions -----------------------------------------------------------
    def _set_pick(self, i: int, file: Optional[str], auto: bool = False) -> None:
        st = self.stations[i]
        frames = self._frames(st)
        self._picks = [p for p in self._picks if p["file"] not in frames]
        if file is not None:
            self._picks.append({"file": file, "station": st.key, "auto": auto, "by": self.user,
                                "at": datetime.now().isoformat(timespec="seconds")})
            if st.key in self._no_usable:
                self._no_usable.remove(st.key)
        self._derive()

    def _drop_picks(self, files: set) -> None:
        """Remove only the picks on these files (other conflict candidates stay)."""
        self._picks = [p for p in self._picks if p["file"] not in files]
        self._derive()

    def _check_pickable(self, i: int, file: str) -> None:
        if file not in self.stations[i].pickable:
            raise NotPickable(f"{file} is not a bottom frame of this station")

    @_transaction
    def pick(self, i: int, file: str) -> None:
        self._check_pickable(i, file)
        if file in self._knocked:
            raise NotPickable(f"{file} is knocked out; press U to bring it back first")
        self._set_pick(i, file)
        self.save()

    def _after_knock(self, i: int) -> Optional[str]:
        if self.pick_of(i) is None and not self._station_picks[i]:
            left = [f for f in self.stations[i].pickable if f not in self._knocked]
            if len(left) == 1:
                self._set_pick(i, left[0], auto=True)
                return left[0]
        return None

    @_transaction
    def knock_out(self, i: int, file: str) -> Optional[str]:
        self._check_pickable(i, file)
        self._knocked.add(file)
        self._drop_picks({file})
        auto = self._after_knock(i)
        self.save()
        return auto

    @_transaction
    def knock_out_group(self, i: int, group_key: str) -> Optional[str]:
        files = [f for g in self.stations[i].groups if g.key == group_key for f in g.files
                 if f in self.stations[i].pickable]
        if not files:
            raise NotPickable(f"Group {group_key} has no bottom frames")
        self._knocked.update(files)
        self._drop_picks(set(files))
        auto = self._after_knock(i)
        self.save()
        return auto

    @_transaction
    def unknock(self, i: int, file: str) -> None:
        self._knocked.discard(file)
        p = self._valid_pick(i)
        if p and p.get("auto"):
            self._set_pick(i, None)
        self.save()

    @_transaction
    def mark_no_usable(self, i: int) -> None:
        self._set_pick(i, None)
        key = self.stations[i].key
        if key not in self._no_usable:
            self._no_usable.append(key)
        self.save()

    @_transaction
    def clear(self, i: int) -> None:
        self._set_pick(i, None)
        key = self.stations[i].key
        if key in self._no_usable:
            self._no_usable.remove(key)
        self.save()

    @_transaction
    def set_photo(self, i: int, file: str) -> None:
        st = self.stations[i]
        if file not in st.clipboard_files:
            raise NotPickable(f"{file} is not a clipboard frame of this station")
        self._photos[st.key] = file
        self._derive()
        self.save()

    def photo(self, i: int, scores: dict) -> Optional[str]:
        st = self.stations[i]
        chosen = self._photos.get(st.key)
        if chosen in st.clipboard_files:
            return chosen
        return _sharpest(st.clipboard_files, scores)

    def suggestion(self, i: int, scores: dict) -> Optional[str]:
        return _sharpest([f for f in self.stations[i].pickable if f not in self._knocked], scores)

    # ---- persistence -------------------------------------------------------
    def save(self) -> None:
        data = {"version": 1, "settings": asdict(self.settings), "picks": self._picks,
                "no_usable": self._no_usable, "photos": self._photos,
                "knocked_out": sorted(self._knocked)}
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
