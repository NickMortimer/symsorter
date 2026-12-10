import os
import stat
import tempfile
from pathlib import Path

import yaml

from symsorter import keymap

_YAML_SUFFIXES = {".yaml", ".yml"}


def class_yaml_path(path: Path) -> Path:
    """Path a class list is written to.

    ``.yaml`` and ``.yml`` are written in place. Any other suffix, including
    ``.txt`` and ``.names``, is left untouched and the YAML is written to the
    sibling ``<stem>.yaml``.
    """
    path = Path(path)
    if path.suffix.lower() in _YAML_SUFFIXES:
        return path
    return path.with_suffix(".yaml")


class ClassManager:
    def __init__(self, class_file=None):
        self.classes = []                 # list[str] (UI order)
        self.class_keystrokes = {}        # idx -> str
        self.class_descriptions = {}      # idx -> str
        self.class_ids = {}               # idx -> persistent int id
        self.id_to_index = {}             # persistent id -> idx
        self.aliases = {}                 # idx -> list[str] of old names
        self.colours = {}                 # idx -> str
        self.class_file_path = class_file
        self.last_used_class_idx = None

    def load(self, class_file_path) -> bool:
        if isinstance(class_file_path, str):
            class_file_path = Path(class_file_path)
        if not class_file_path or not class_file_path.exists():
            print(f"Class file not found: {class_file_path}")
            return False

        self.classes = []
        self.class_keystrokes = {}
        self.class_descriptions = {}
        self.class_ids = {}
        self.id_to_index = {}
        self.aliases = {}
        self.colours = {}

        suffix = class_file_path.suffix.lower()
        if suffix in (".yaml", ".yml"):
            with open(class_file_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            class_list = data.get("classes", [])
            for entry in class_list:
                if isinstance(entry, dict) and "name" in entry:
                    idx = len(self.classes)
                    name = (entry.get("name") or "").strip()
                    if not name:
                        continue
                    self.classes.append(name)
                    # persistent ID from YAML, fallback to index
                    cid = entry.get("class_id", idx)
                    try:
                        cid = int(cid)
                    except Exception:
                        cid = idx
                    self.class_ids[idx] = cid
                    self.id_to_index[cid] = idx

                    key = str(entry.get("keystroke", "") or "").strip()
                    if key:
                        self.class_keystrokes[idx] = key
                    desc = str(entry.get("description", "") or "").strip()
                    if desc:
                        self.class_descriptions[idx] = desc
                    aliases = _alias_list(entry.get("aliases"))
                    if aliases:
                        self.aliases[idx] = aliases
                    colour = str(entry.get("colour", "") or "").strip()
                    if colour:
                        self.colours[idx] = colour
                elif isinstance(entry, str):
                    idx = len(self.classes)
                    name = entry.strip()
                    if not name:
                        continue
                    self.classes.append(name)
                    self.class_ids[idx] = idx
                    self.id_to_index[idx] = idx
        else:
            # Simple text formats
            with open(class_file_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if ":" in line:
                        name, key = line.split(":", 1)
                        name, key = name.strip(), key.strip()
                        if not name:
                            continue
                        idx = len(self.classes)
                        self.classes.append(name)
                        self.class_ids[idx] = idx
                        self.id_to_index[idx] = idx
                        if key:
                            self.class_keystrokes[idx] = key
                    else:
                        idx = len(self.classes)
                        self.classes.append(line)
                        self.class_ids[idx] = idx
                        self.id_to_index[idx] = idx

        self.class_file_path = class_file_path
        print(f"Loaded {len(self.classes)} classes from {class_file_path}")
        return True

    def get_persistent_id(self, class_idx: int) -> int:
        return int(self.class_ids.get(class_idx, class_idx))

    def resolve(self, name: str) -> int | None:
        """Index of a current class name, or of an alias. None if unknown."""
        for idx, current in enumerate(self.classes):
            if current == name:
                return idx
        for idx, names in self.aliases.items():
            if name in names:
                return idx
        return None

    def bindings(self, screen: str) -> tuple[dict[int, tuple[str, ...]], list[str]]:
        """Number key (when idx < 9) then a free own key, plus warnings.

        A clash is ``"<name>: key <KEY> clashes with <what>"``. ``<KEY>``
        is ``keymap.normalise_key`` form. ``<what>`` is the reserved action
        names, ``class number keys``, or the other classes that use that own key.
        A keystroke ``normalise_key`` rejects is skipped and warned as
        ``"<name>: key <raw> is not a valid key (<error>)"``.
        """
        reserved = keymap.reserved(screen)
        numbers = set(keymap.CLASS_NUMBER_KEYS)
        actions = _actions_by_key(screen)
        own: dict[int, str] = {}
        warnings: list[str] = []
        for idx, name in enumerate(self.classes):
            raw = self.class_keystrokes.get(idx, "")
            if not raw:
                continue
            try:
                own[idx] = keymap.normalise_key(raw)
            except ValueError as exc:
                warnings.append(f"{name}: key {raw!r} is not a valid key ({exc})")
        shared: dict[str, list[int]] = {}
        for idx, key in own.items():
            if key in reserved or key in numbers:
                continue
            shared.setdefault(key, []).append(idx)

        bound: dict[int, tuple[str, ...]] = {}
        for idx, name in enumerate(self.classes):
            keys: list[str] = []
            if idx < len(keymap.CLASS_NUMBER_KEYS):
                keys.append(keymap.CLASS_NUMBER_KEYS[idx])
            key = own.get(idx)
            if key is not None:
                if key in reserved:
                    clash = ", ".join(actions.get(key, ())) or "a reserved key"
                    warnings.append(f"{name}: key {key} clashes with {clash}")
                elif key in numbers:
                    warnings.append(f"{name}: key {key} clashes with class number keys")
                elif len(shared[key]) > 1:
                    others = [self.classes[i] for i in shared[key] if i != idx]
                    warnings.append(
                        f"{name}: key {key} clashes with {', '.join(others)}"
                    )
                else:
                    keys.append(key)
            bound[idx] = tuple(keys)
        return bound, warnings

    def add(
        self,
        name: str,
        keystroke: str = "",
        description: str = "",
        colour: str = "",
    ) -> int:
        """Append a class. Returns its new class_id (max existing + 1, or 0)."""
        name = name.strip()
        self._refuse_name(name)
        idx = len(self.classes)
        cid = max(self.class_ids.values()) + 1 if self.class_ids else 0
        self.classes.append(name)
        self.class_ids[idx] = cid
        self.id_to_index[cid] = idx
        keystroke = keystroke.strip()
        if keystroke:
            self.class_keystrokes[idx] = keystroke
        description = description.strip()
        if description:
            self.class_descriptions[idx] = description
        colour = colour.strip()
        if colour:
            self.colours[idx] = colour
        return cid

    def rename(self, idx: int, new_name: str) -> None:
        """Rename a class and keep the old name as an alias."""
        new_name = new_name.strip()
        self._refuse_name(new_name)
        old = self.classes[idx]
        self.aliases.setdefault(idx, []).append(old)
        self.classes[idx] = new_name

    def remove(self, idx: int) -> None:
        rows = self._rows()
        rows.pop(idx)
        self._set_rows(rows)

    def move(self, idx: int, new_idx: int) -> None:
        """Move the class at ``idx`` to ``new_idx`` in the list after removal."""
        rows = self._rows()
        row = rows.pop(idx)
        rows.insert(new_idx, row)
        self._set_rows(rows)

    def save(self, path: Path) -> Path:
        """Write YAML ``classes:`` entries. Optional fields are omitted when unset.

        Returns the path written. A ``.txt`` or ``.names`` path is not modified;
        the YAML goes to the sibling from ``class_yaml_path``, and
        ``class_file_path`` becomes that path.

        The text is written to a temporary file in the same directory, then
        ``os.replace`` puts it in place. The temp file is chmod'd first:
        an existing target keeps its mode, a new file gets ``0o666 & ~umask``.
        ``mkstemp`` itself is ``0o600``, and replace would otherwise publish
        that. A failure leaves any existing file as it was.
        """
        entries = []
        for idx, name in enumerate(self.classes):
            entry: dict = {
                "name": name,
                "class_id": int(self.class_ids.get(idx, idx)),
            }
            keystroke = self.class_keystrokes.get(idx, "")
            if keystroke:
                entry["keystroke"] = keystroke
            description = self.class_descriptions.get(idx, "")
            if description:
                entry["description"] = description
            colour = self.colours.get(idx, "")
            if colour:
                entry["colour"] = colour
            aliases = self.aliases.get(idx) or []
            if aliases:
                entry["aliases"] = list(aliases)
            entries.append(entry)
        text = yaml.safe_dump(
            {"classes": entries},
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
        )
        path = class_yaml_path(path)
        if path.exists():
            mode = stat.S_IMODE(path.stat().st_mode)
        else:
            # Reading umask sets it. 0o777 makes a file created in this
            # window mode 0, rather than world-writable from umask(0).
            umask = os.umask(0o777)
            try:
                mode = 0o666 & ~umask
            finally:
                os.umask(umask)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
            os.chmod(tmp_name, mode)
            os.replace(tmp_name, path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        self.class_file_path = path
        return path

    def _refuse_name(self, name: str) -> None:
        if not name:
            raise ValueError("class name is empty")
        if self.resolve(name) is not None:
            raise ValueError(f"class name {name!r} is already a name or alias")

    def _rows(self) -> list[dict]:
        rows = []
        for idx, name in enumerate(self.classes):
            rows.append(
                {
                    "name": name,
                    "class_id": int(self.class_ids.get(idx, idx)),
                    "keystroke": self.class_keystrokes.get(idx, ""),
                    "description": self.class_descriptions.get(idx, ""),
                    "colour": self.colours.get(idx, ""),
                    "aliases": list(self.aliases.get(idx, [])),
                }
            )
        return rows

    def _set_rows(self, rows: list[dict]) -> None:
        self.classes = []
        self.class_keystrokes = {}
        self.class_descriptions = {}
        self.class_ids = {}
        self.id_to_index = {}
        self.aliases = {}
        self.colours = {}
        for idx, row in enumerate(rows):
            self.classes.append(row["name"])
            cid = int(row["class_id"])
            self.class_ids[idx] = cid
            self.id_to_index[cid] = idx
            if row["keystroke"]:
                self.class_keystrokes[idx] = row["keystroke"]
            if row["description"]:
                self.class_descriptions[idx] = row["description"]
            if row["colour"]:
                self.colours[idx] = row["colour"]
            if row["aliases"]:
                self.aliases[idx] = list(row["aliases"])


def class_id_text(class_id) -> str:
    """Tooltip text for a label's class id; None means its class was removed."""
    return "(removed class)" if class_id is None else f"ID: {class_id}"


def displayed_class_name(manager, stored: str) -> str:
    """Current class name for a stored label.

    ``resolve`` maps an alias to the class. The stored label is kept when the
    name is unknown. Names are not rewritten on disk.
    """
    if manager is None or not stored:
        return stored or ""
    idx = manager.resolve(stored)
    if not isinstance(idx, int):
        return stored
    classes = getattr(manager, "classes", None) or []
    if idx < 0 or idx >= len(classes):
        return stored
    return classes[idx]


def _alias_list(value) -> list[str]:
    if not isinstance(value, list):
        return []
    names = []
    for item in value:
        if not isinstance(item, str):
            continue
        text = item.strip()
        if text:
            names.append(text)
    return names


def _actions_by_key(screen: str) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for binding in keymap.SCREENS[screen]:
        for key in binding.keys:
            canon = keymap.normalise_key(key)
            names = found.setdefault(canon, [])
            if binding.action not in names:
                names.append(binding.action)
    return found