"""Reference strip state, Qt-free: one slot per golden class showing that class's current
reference (cycled in manifest order) or, after a stamping commit, the seed it added."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class Slot:
    cls: str
    ref_id: str          # the class's current reference
    seed: Optional[str]  # candidate id of the seed shown in place of the reference, if any
    caption: str
    active: bool


class StripState:
    """``refs`` carry ``id``, ``cls`` and ``label`` and come in strip order (classes turtle
    first, each class's references in manifest order). The first reference starts active."""

    def __init__(self, refs: Sequence) -> None:
        if not refs:
            raise ValueError("no references")
        self._refs: Dict[str, Tuple[str, str]] = {r.id: (r.cls, r.label) for r in refs}
        self._by_cls: Dict[str, List[str]] = {}
        for r in refs:
            self._by_cls.setdefault(r.cls, []).append(r.id)
        self._label_cls = {r.label: r.cls for r in refs}
        self._index: Dict[str, int] = {c: 0 for c in self._by_cls}
        self._seed: Dict[str, Tuple[str, str]] = {}  # class -> (candidate id, label)
        self._active: str = refs[0].id

    @classmethod
    def from_history(cls, refs: Sequence, history: Iterable, active: str) -> "StripState":
        """The state a live session would have reached. Each screen's seeds land at its commit,
        after any reference change made while it was on view, i.e. after the reference that
        ranks the next screen (``active`` for the last one) was selected."""
        s = cls(refs)
        pending: Mapping[str, str] = {}
        for h in history:
            s.select(h.active_ref)
            s.seeded(pending)
            pending = h.seeds_added
        s.select(active)
        s.seeded(pending)
        return s

    @property
    def active(self) -> str:
        return self._active

    def current(self, cls: str) -> str:
        return self._by_cls[cls][self._index[cls]]

    def slots(self) -> List[Slot]:
        active_cls = self._refs[self._active][0]
        out = []
        for c in self._by_cls:
            rid = self.current(c)
            seed = self._seed.get(c)
            label = self._refs[rid][1]  # the label a stamp gets while this class is active
            caption = f"seed · {label}" if seed else label
            out.append(Slot(c, rid, seed[0] if seed else None, caption, c == active_cls))
        return out

    def select(self, ref_id: str) -> None:
        """Make ref_id active as clicks would: a change of its class's current reference
        clears that class's seed; activating a class at its current reference keeps it."""
        if ref_id not in self._refs:
            raise ValueError(f"unknown reference {ref_id!r}")
        c = self._refs[ref_id][0]
        k = self._by_cls[c].index(ref_id)
        if k != self._index[c]:
            self._index[c] = k
            self._seed.pop(c, None)
        self._active = ref_id

    def click(self, cls: str) -> str:
        """A click on a class slot; returns the reference now active. An inactive slot becomes
        active with its current reference (a seed shown there stays); the active slot moves on
        to the class's next reference (wrapping) and drops its seed."""
        if cls not in self._by_cls:
            raise ValueError(f"unknown class {cls!r}")
        if cls == self._refs[self._active][0]:
            self._index[cls] = (self._index[cls] + 1) % len(self._by_cls[cls])
            self._seed.pop(cls, None)
        self._active = self.current(cls)
        return self._active

    def seeded(self, seeds_added: Mapping[str, str]) -> None:
        """A commit's seeds (label -> candidate id) take their classes' slots. When one class
        got several, the seed of its current reference's label wins, else the first."""
        by_cls: Dict[str, List[Tuple[str, str]]] = {}
        for label, cid in seeds_added.items():
            if label in self._label_cls:
                by_cls.setdefault(self._label_cls[label], []).append((cid, label))
        for c, got in by_cls.items():
            want = self._refs[self.current(c)][1]
            self._seed[c] = next((g for g in got if g[1] == want), got[0])

    def snapshot(self):
        return dict(self._index), dict(self._seed), self._active

    def restore(self, snap) -> None:
        index, seed, active = snap
        self._index, self._seed, self._active = dict(index), dict(seed), active
