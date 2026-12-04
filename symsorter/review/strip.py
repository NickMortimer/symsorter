"""Reference state, Qt-free: per golden class its current reference (picked in the popup),
the seed shown in its place after a stamping commit, and its sort (high | low | look).
The grid's top-left cell shows the active class; the popup lists every class."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from symsorter.review.contract import SORTS


@dataclass(frozen=True)
class Slot:
    cls: str
    ref_id: str          # the class's current reference
    seed: Optional[str]  # candidate id of the seed shown in place of the reference, if any
    caption: str
    active: bool
    sort: str = "high"


class StripState:
    """``refs`` carry ``id``, ``cls``, ``label`` and ``sort`` and come in popup order (classes
    turtle first, each class's references in manifest order). The first reference starts
    active; each class starts at its references' sort."""

    def __init__(self, refs: Sequence) -> None:
        if not refs:
            raise ValueError("no references")
        self._refs: Dict[str, Tuple[str, str]] = {r.id: (r.cls, r.label) for r in refs}
        self._by_cls: Dict[str, List[str]] = {}
        self._sort: Dict[str, str] = {}
        for r in refs:
            self._by_cls.setdefault(r.cls, []).append(r.id)
            self._sort.setdefault(r.cls, r.sort)
        self._label_cls = {r.label: r.cls for r in refs}
        self._index: Dict[str, int] = {c: 0 for c in self._by_cls}
        self._seed: Dict[str, Tuple[str, str]] = {}  # class -> (candidate id, label)
        self._active: str = refs[0].id

    @classmethod
    def from_history(cls, refs: Sequence, history: Iterable, active: str,
                     active_sort: Optional[str] = None) -> "StripState":
        """The state a live session would have reached. Each screen's reference and sort are
        selected as it is ranked; its seeds land at its commit, after any change made while it
        was on view, i.e. after the reference that ranks the next screen (``active`` for the
        last one) was selected. ``active_sort`` is the sort of the screen on view."""
        s = cls(refs)
        pending: Mapping[str, str] = {}
        for h in history:
            s.select(h.active_ref)
            if getattr(h, "sort", None) is not None:
                s.set_sort(s._refs[h.active_ref][0], h.sort)
            s.seeded(pending)
            pending = h.seeds_added
        s.select(active)
        if active_sort is not None:
            s.set_sort(s._refs[active][0], active_sort)
        s.seeded(pending)
        return s

    @property
    def active(self) -> str:
        return self._active

    def current(self, cls: str) -> str:
        return self._by_cls[cls][self._index[cls]]

    def refs_of(self, cls: str) -> List[str]:
        return list(self._by_cls[cls])

    def sort(self, cls: str) -> str:
        return self._sort[cls]

    def sorts(self) -> Dict[str, str]:
        return dict(self._sort)

    def set_sort(self, cls: str, sort: str) -> None:
        if cls not in self._by_cls:
            raise ValueError(f"unknown class {cls!r}")
        if sort not in SORTS:
            raise ValueError(f"sort must be one of {SORTS}, got {sort!r}")
        self._sort[cls] = sort

    def slots(self) -> List[Slot]:
        active_cls = self._refs[self._active][0]
        out = []
        for c in self._by_cls:
            rid = self.current(c)
            seed = self._seed.get(c)
            label = self._refs[rid][1]  # the label a stamp gets while this class is active
            caption = f"seed · {label}" if seed else label
            out.append(Slot(c, rid, seed[0] if seed else None, caption, c == active_cls,
                            self._sort[c]))
        return out

    def cell(self) -> Slot:
        """The active class, as the reference cell shows it."""
        return next(x for x in self.slots() if x.active)

    def select(self, ref_id: str) -> None:
        """Make ref_id active: a change of its class's current reference clears that class's
        seed; activating a class at its current reference keeps it."""
        if ref_id not in self._refs:
            raise ValueError(f"unknown reference {ref_id!r}")
        c = self._refs[ref_id][0]
        k = self._by_cls[c].index(ref_id)
        if k != self._index[c]:
            self._index[c] = k
            self._seed.pop(c, None)
        self._active = ref_id

    def seeded(self, seeds_added: Mapping[str, str]) -> None:
        """A commit's seeds (label -> candidate id) take their classes' places. When one class
        got several, the seed of its current reference's label wins, else the first."""
        by_cls: Dict[str, List[Tuple[str, str]]] = {}
        for label, cid in seeds_added.items():
            if label in self._label_cls:
                by_cls.setdefault(self._label_cls[label], []).append((cid, label))
        for c, got in by_cls.items():
            want = self._refs[self.current(c)][1]
            self._seed[c] = next((g for g in got if g[1] == want), got[0])

    def snapshot(self):
        return dict(self._index), dict(self._seed), self._active, dict(self._sort)

    def restore(self, snap) -> None:
        index, seed, active, sort = snap
        self._index, self._seed, self._active = dict(index), dict(seed), active
        self._sort = dict(sort)
