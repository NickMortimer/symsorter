"""Qt-free group engine for the review session: one tile per group, labels from references,
score ranges, per-label seeds, undo and replay."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Collection, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import rankdata

from .contract import REJECT_CLASS, SORTS, ContractError, DecisionRow


BLEND = 0.8
REJECTED = "rejected"
UNSURE = "unsure"


@dataclass(frozen=True)
class RefSpec:
    id: str
    label: str
    emb: np.ndarray
    score_range: Optional[Tuple[float, float]]
    weight: float
    cls: str = ""         # golden class: the sort is set per class
    sort: str = "high"    # the class's starting sort (high | low | look)


@dataclass(frozen=True)
class ScreenResult:
    screen: int
    active_ref: str
    active_range: Optional[Tuple[float, float]]
    blend: float
    shown: Tuple[str, ...]
    labels: Dict[str, str]
    unsure: Tuple[str, ...]
    single_rejects: Tuple[str, ...]
    carried: Dict[str, str]
    seeds_added: Dict[str, str]
    sort: str = "high"


class ReviewEngine:
    """Candidates fall into groups (``groups[i] is None`` -> own group). Each screen shows the
    top ``tiles`` eligible groups for the active reference, one tile per group: the group's
    highest-score undecided sighting. A candidate without a score (None/NaN) is picked last
    within its group and is outside every score range; groups whose shown sighting has no score
    come after every scored group on a screen, ordered among themselves by similarity alone.
    The blended rank (score_pct and sim_pct) is computed over the scored eligible groups.
    Each golden class has a sort: "high" blends w*score_pct + (1-w)*sim_pct, "low" blends
    w*(1-score_pct) + (1-w)*sim_pct (unscored last in both), "look" ranks every eligible group,
    scored or not, by similarity alone."""

    def __init__(self, ids: Sequence[str], scores: Sequence[Optional[float]], emb: np.ndarray,
                 groups: Sequence[Optional[str]], refs: Sequence[RefSpec], tiles: int, active: str):
        emb = np.asarray(emb, dtype=np.float32)
        n = len(ids)
        if len(scores) != n or len(groups) != n or emb.ndim != 2 or len(emb) != n:
            raise ValueError("ids, scores, groups and emb must have the same length")
        if len(set(ids)) != n:
            raise ValueError("candidate ids must be unique")
        if tiles < 1:
            raise ValueError("tiles must be >= 1")
        if not refs:
            raise ValueError("no references")
        self._refs: Dict[str, RefSpec] = {}
        self._sort: Dict[str, str] = {}  # class -> sort
        for r in refs:
            if r.id in self._refs:
                raise ValueError(f"duplicate reference id {r.id!r}")
            if r.sort not in SORTS:
                raise ValueError(f"reference {r.id!r}: sort must be one of {SORTS}, got {r.sort!r}")
            self._sort.setdefault(r.cls, r.sort)
            if np.shape(r.emb) != (emb.shape[1],):
                raise ValueError(f"reference {r.id!r}: embedding width differs from candidates")
            self._refs[r.id] = r
        if active not in self._refs:
            raise ValueError(f"unknown active reference {active!r}")

        self._ids = list(ids)
        self._index = {i: k for k, i in enumerate(self._ids)}
        self._emb = emb
        self._tiles = int(tiles)
        self._score = np.array([np.nan if v is None else float(v) for v in scores], dtype=np.float64)
        self._key = np.where(np.isnan(self._score), -np.inf, self._score)
        self._score_pct = rankdata(self._key, method="average") / n if n else self._key

        slot: Dict[str, int] = {}
        members: List[List[int]] = []
        self._group_of = np.empty(n, dtype=np.int64)
        for k, g in enumerate(groups):
            if g is None or g not in slot:
                if g is not None:
                    slot[g] = len(members)
                members.append([])
            gi = len(members) - 1 if g is None else slot[g]
            members[gi].append(k)
            self._group_of[k] = gi
        self._members = [np.array(m, dtype=np.int64) for m in members]

        self._ref_sim = {r.id: emb @ np.asarray(r.emb, dtype=np.float32) for r in refs}
        self._label_sim: Dict[str, np.ndarray] = {}
        for r in refs:
            s = self._ref_sim[r.id]
            self._label_sim[r.label] = (s if r.label not in self._label_sim
                                        else np.maximum(self._label_sim[r.label], s))

        self._active = active
        self._decided = np.zeros(n, dtype=bool)
        self._shown = np.array([self._pick(m) for m in self._members], dtype=np.int64)
        self._seeds: Dict[str, List[str]] = {}
        self._seed_sim: Dict[str, np.ndarray] = {}
        self._history: List[ScreenResult] = []
        self._screen_no = 1
        self._cache: Optional[Tuple[List[int], str, str]] = None  # (tiles, ref id, sort)
        self._snapshot = None
        self._prev_snapshot = None

    # --- state ------------------------------------------------------------------------------

    @property
    def screen_no(self) -> int:
        return self._screen_no

    @property
    def remaining(self) -> int:
        """Undecided candidates."""
        return int((~self._decided).sum())

    @property
    def groups_left(self) -> int:
        return int((self._shown >= 0).sum())

    @property
    def done(self) -> bool:
        return self.groups_left == 0

    @property
    def ref_ids(self) -> List[str]:
        return list(self._refs)

    @property
    def active(self) -> str:
        return self._active

    @property
    def history(self) -> List[ScreenResult]:
        return list(self._history)

    @property
    def seeds(self) -> Dict[str, List[str]]:
        return {label: list(v) for label, v in self._seeds.items()}

    @property
    def undo_target(self) -> Optional[int]:
        """Screen number that undo() would take back, or None."""
        if self._snapshot is None or not self._history:
            return None
        return self._history[-1].screen

    def set_active(self, ref_id: str) -> None:
        """Rank the next screen by this reference; the screen on view stays."""
        if ref_id not in self._refs:
            raise ValueError(f"unknown reference {ref_id!r}")
        self._active = ref_id

    @property
    def active_sort(self) -> str:
        return self._sort[self._refs[self._active].cls]

    def sort_of(self, cls: str) -> str:
        if cls not in self._sort:
            raise ValueError(f"unknown class {cls!r}")
        return self._sort[cls]

    def set_sort(self, cls: str, sort: str) -> None:
        """Rank the next screen of every reference of this class by this sort; the screen
        on view stays (rerank() to rank it again)."""
        if cls not in self._sort:
            raise ValueError(f"unknown class {cls!r}")
        if sort not in SORTS:
            raise ValueError(f"sort must be one of {SORTS}, got {sort!r}")
        self._sort[cls] = sort

    def rerank(self) -> None:
        """Drop the screen on view so current_screen() ranks it again by the active reference.
        Only for a screen nothing has been decided on; it leaves no trace in the history."""
        self._cache = None

    def is_decided(self, cid: str) -> bool:
        if cid not in self._index:
            raise ValueError(f"unknown candidate {cid!r}")
        return bool(self._decided[self._index[cid]])

    def members(self, cid: str) -> List[str]:
        """Every sighting of cid's group, decided or not, in candidate order."""
        if cid not in self._index:
            raise ValueError(f"unknown candidate {cid!r}")
        return [self._ids[m] for m in self._members[self._group_of[self._index[cid]]]]

    # --- ranking ----------------------------------------------------------------------------

    def _pick(self, m: np.ndarray) -> int:
        """Shown sighting of a group: highest-score undecided member (ties: candidate order)."""
        m = m[~self._decided[m]]
        return int(m[np.argmax(self._key[m])]) if len(m) else -1

    def _screen(self) -> Tuple[List[int], str, str]:
        if self._cache is not None:
            return self._cache
        ref = self._refs[self._active]
        sort = self._sort[ref.cls]
        shown = np.sort(self._shown[self._shown >= 0])
        if ref.score_range is not None:
            lo, hi = ref.score_range
            sc = self._score[shown]
            shown = shown[(sc >= lo) & (sc <= hi)]  # NaN compares False: outside every range
        if len(shown) == 0:
            return [], ref.id, sort  # not cached: another reference may find groups
        sim = self._ref_sim[ref.id]
        if ref.label in self._seed_sim:
            sim = np.maximum(sim, self._seed_sim[ref.label])
        if sort == "look":  # similarity alone, scored and unscored together
            order = list(shown[np.argsort(-sim[shown], kind="stable")])
        else:
            scored = ~np.isnan(self._score[shown])
            top, rest = shown[scored], shown[~scored]
            w = float(ref.weight)
            order = []
            if len(top):
                pct = self._score_pct[top] if sort == "high" else 1 - self._score_pct[top]
                rank = w * pct + (1 - w) * rankdata(sim[top], method="average") / len(top)
                order += list(top[np.argsort(-rank, kind="stable")])
            # unscored groups come after every scored one, ordered by sim alone
            order += list(rest[np.argsort(-sim[rest], kind="stable")])
        idx = [int(k) for k in order[: self._tiles]]
        self._cache = (idx, ref.id, sort)
        return self._cache

    def current_screen(self) -> List[str]:
        return [self._ids[k] for k in self._screen()[0]]

    # --- commit -----------------------------------------------------------------------------

    def commit(self, labels: Mapping[str, str], unsure: Collection[str] = (),
               single_rejects: Collection[str] = ()) -> ScreenResult:
        idx, ref_id, sort = self._screen()
        if not idx:
            raise ValueError("no tiles on screen for the active reference")
        shown = tuple(self._ids[k] for k in idx)
        on = set(shown)
        labels, unsure, xs = dict(labels), set(unsure), set(single_rejects)
        if not set(labels) <= on or not unsure <= on:
            raise ValueError("labelled/unsure ids must be on the current screen")
        if set(labels) & unsure:
            raise ValueError("a tile can't be both labelled and unsure")
        known = {r.label for r in self._refs.values()}
        bad = {v for v in labels.values() if v not in known}
        if bad:
            raise ValueError(f"labels without a reference: {sorted(bad)}")
        if REJECT_CLASS in labels.values():
            raise ValueError(f"{REJECT_CLASS!r} is not a stamp label: a reject-marked tile is "
                             "logged unstamped")
        groups_on = {int(self._group_of[k]) for k in idx}
        for x in xs:
            k = self._index.get(x)
            if k is None or int(self._group_of[k]) not in groups_on or self._decided[k]:
                raise ValueError(f"{x!r} is not an undecided sighting of a group on screen")
            if x in labels or x in unsure:
                raise ValueError(f"{x!r} is stamped or unsure and can't be rejected on its own")

        res_labels: Dict[str, str] = {}
        carried: Dict[str, str] = {}
        rejects: List[str] = []
        rejected_shown: List[int] = []  # shown tiles whose group was rejected outright
        decide: List[int] = []
        for k in idx:
            sid = self._ids[k]
            m = self._members[self._group_of[k]]
            und = [int(j) for j in m[~self._decided[m]]]
            gx = [j for j in und if self._ids[j] in xs]
            rest = [j for j in und if j != k and self._ids[j] not in xs]
            rejects += [self._ids[j] for j in gx]
            if sid in labels:
                res_labels[sid] = labels[sid]
                fate: Optional[str] = labels[sid]
            elif sid in unsure:
                fate = UNSURE
            elif not gx:
                fate = REJECTED
                rejected_shown.append(k)
            else:
                fate = None  # only the single-rejected sightings are decided; the group stays
            if fate is None:
                decide += gx
            else:
                carried.update((self._ids[j], fate) for j in rest)
                decide += und

        seeds_added: Dict[str, str] = {}
        for label in dict.fromkeys(res_labels.values()):
            stamped = [k for k in idx if res_labels.get(self._ids[k]) == label]
            seeds_added[label] = self._ids[self._least_like(label, stamped)]
        if REJECT_CLASS in self._label_sim and rejected_shown:  # only with reject references
            seeds_added[REJECT_CLASS] = self._ids[self._least_like(REJECT_CLASS, rejected_shown)]

        ref = self._refs[ref_id]
        self._prev_snapshot = self._snapshot
        self._snapshot = (self._decided.copy(), self._shown.copy(),
                          {lb: list(v) for lb, v in self._seeds.items()}, dict(self._seed_sim))
        self._decided[decide] = True
        for g in {int(self._group_of[k]) for k in decide}:
            self._shown[g] = self._pick(self._members[g])
        for label, sid in seeds_added.items():
            s = self._emb @ self._emb[self._index[sid]]
            self._seed_sim[label] = (s if label not in self._seed_sim
                                     else np.maximum(self._seed_sim[label], s))
            self._seeds.setdefault(label, []).append(sid)

        res = ScreenResult(self._screen_no, ref.id, ref.score_range, float(ref.weight), shown,
                           res_labels, tuple(i for i in shown if i in unsure), tuple(rejects),
                           carried, seeds_added, sort)
        self._history.append(res)
        self._screen_no += 1
        self._cache = None
        return res

    def _least_like(self, label: str, ks: List[int]) -> int:
        """The one of ``ks`` least like ``label``'s references and seeds so far: the new seed
        that widens what the label's ranking finds."""
        target = self._label_sim[label][ks]
        if label in self._seed_sim:
            target = np.maximum(target, self._seed_sim[label][ks])
        return ks[int(np.argmin(target))]

    # --- undo / replay ----------------------------------------------------------------------

    def rollback(self) -> None:
        """Take back the last commit() as if it never happened (undo stays available
        for the screen before it). Used when its log row could not be written."""
        prev = self._prev_snapshot
        if self.undo() is None:
            raise ValueError("nothing to roll back")
        self._snapshot = prev
        self._prev_snapshot = None

    def undo(self) -> Optional[int]:
        """Take back the last screen; it comes back ranked by the reference and sort it was
        shown with."""
        if self._snapshot is None or not self._history:
            return None
        self._decided, self._shown, self._seeds, self._seed_sim = self._snapshot
        self._snapshot = None
        last = self._history.pop()
        self._screen_no = last.screen
        self._active = last.active_ref
        self._sort[self._refs[last.active_ref].cls] = last.sort
        self._cache = None
        return last.screen

    def apply(self, row: DecisionRow) -> None:
        if row.undo is not None:
            last = self._history[-1].screen if self._history else None
            if row.undo != last:
                raise ContractError(f"undo row targets screen {row.undo}, last screen is {last}")
            if self.undo() is None:
                raise ContractError(f"undo row for screen {row.undo}: nothing left to undo")
            return
        if row.screen != self._screen_no:
            raise ContractError(f"row is screen {row.screen}, engine is at screen {self._screen_no}")
        if row.active_ref not in self._refs:
            raise ContractError(f"screen {row.screen}: unknown reference {row.active_ref!r}")
        cls = self._refs[row.active_ref].cls
        prev_active, prev_cache, prev_sort = self._active, self._cache, self._sort[cls]
        self._active, self._cache = row.active_ref, None
        if row.sort is not None:  # an old row without a sort keeps the class's sort
            self._sort[cls] = row.sort

        def fail(msg: str) -> None:
            self._active, self._cache, self._sort[cls] = prev_active, prev_cache, prev_sort
            raise ContractError(f"screen {row.screen}: {msg}")

        if tuple(row.shown) != tuple(self.current_screen()):
            fail("logged tiles differ from the ranking")
        try:
            res = self.commit(row.labels, row.unsure, row.single_rejects)
        except ValueError as e:
            fail(str(e))
        if res.carried != dict(row.carried):
            self.rollback()
            fail("logged carried decisions differ from the groups")
        if res.seeds_added != dict(row.seeds_added):
            self.rollback()
            fail("logged seeds differ from the ranking")
