"""Qt-free ranking engine for the review session (view-once screens, seeds, undo, replay)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Collection, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import rankdata

from .contract import ContractError, DecisionRow

BLEND = 0.8


@dataclass(frozen=True)
class ScreenResult:
    screen: int
    key: str
    shown: Tuple[str, ...]
    positive: Tuple[str, ...]
    unsure: Tuple[str, ...]
    seed_added: Optional[str]


class ReviewEngine:
    def __init__(self, ids: Sequence[str], scores: Sequence[Optional[float]], emb: np.ndarray,
                 golden: np.ndarray, tiles: int, blend: float = BLEND):
        emb = np.asarray(emb, dtype=np.float32)
        golden = np.asarray(golden, dtype=np.float32)
        if len(golden) == 0:
            raise ValueError("golden set is empty")
        if len(ids) != len(emb) or len(ids) != len(scores):
            raise ValueError("ids, scores and emb must have the same length")
        if tiles < 1:
            raise ValueError("tiles must be >= 1")
        self._ids = list(ids)
        self._index = {i: k for k, i in enumerate(self._ids)}
        self._emb = emb
        self._tiles = int(tiles)
        self._blend = float(blend)
        n = len(self._ids)
        s = np.array([0.0 if v is None else float(v) for v in scores], dtype=np.float64)
        self._score_pct = rankdata(s, method="average") / n if n else s
        self._maxsim = (emb @ golden.T).max(axis=1) if n else np.zeros(0, dtype=np.float32)
        self._in_pool = np.ones(n, dtype=bool)
        self._seeds: List[str] = []
        self._history: List[ScreenResult] = []
        self._screen_no = 1
        self._cache: Optional[List[int]] = None
        self._snapshot = None
        self._prev_snapshot = None

    @property
    def screen_no(self) -> int:
        return self._screen_no

    @property
    def remaining(self) -> int:
        return int(self._in_pool.sum())

    @property
    def done(self) -> bool:
        return self.remaining == 0

    @property
    def seeds(self) -> List[str]:
        return list(self._seeds)

    @property
    def history(self) -> List[ScreenResult]:
        return list(self._history)

    def _screen_idx(self) -> List[int]:
        if self._cache is None:
            pool = np.flatnonzero(self._in_pool)
            if len(pool) == 0:
                self._cache = []
            else:
                r = (self._blend * self._score_pct[pool]
                     + (1 - self._blend) * rankdata(self._maxsim[pool], method="average") / len(pool))
                self._cache = [int(k) for k in pool[np.argsort(-r, kind="stable")[: self._tiles]]]
        return self._cache

    def current_screen(self) -> List[str]:
        return [self._ids[k] for k in self._screen_idx()]

    def end_screen(self, key: str, selected: Collection[str] = (),
                   unsure: Collection[str] = ()) -> ScreenResult:
        if key not in ("T", "R"):
            raise ValueError(f"key must be 'T' or 'R', got {key!r}")
        idx = self._screen_idx()
        shown = tuple(self._ids[k] for k in idx)
        on = set(shown)
        selected, unsure = set(selected), set(unsure)
        if not selected <= on or not unsure <= on:
            raise ValueError("selected/unsure ids must be on the current screen")
        if key == "T":
            pos = [i for i in shown if (i in selected if selected else True) and i not in unsure]
        elif selected:
            pos = [i for i in shown if i not in selected and i not in unsure]
        else:
            pos = []
        uns = tuple(i for i in shown if i in unsure)
        return self._commit(key, shown, tuple(pos), uns)

    def _commit(self, key: str, shown: Tuple[str, ...], pos: Tuple[str, ...],
                uns: Tuple[str, ...]) -> ScreenResult:
        idx = self._screen_idx()
        seed = None
        if pos:
            sims = [self._maxsim[self._index[i]] for i in pos]
            seed = pos[int(np.argmin(sims))]
        self._prev_snapshot = self._snapshot
        self._snapshot = (self._maxsim.copy(), self._in_pool.copy(), list(self._seeds))
        if seed is not None:
            k = self._index[seed]
            self._maxsim = np.maximum(self._maxsim, self._emb @ self._emb[k])
            self._seeds.append(seed)
        self._in_pool[idx] = False
        res = ScreenResult(self._screen_no, key, shown, pos, uns, seed)
        self._history.append(res)
        self._screen_no += 1
        self._cache = None
        return res

    @property
    def undo_target(self) -> Optional[int]:
        """Screen number that undo() would take back, or None."""
        if self._snapshot is None or not self._history:
            return None
        return self._history[-1].screen

    def rollback(self) -> None:
        """Take back the last end_screen() as if it never happened (undo stays available
        for the screen before it). Used when its log row could not be written."""
        prev = self._prev_snapshot
        if self.undo() is None:
            raise ValueError("nothing to roll back")
        self._snapshot = prev
        self._prev_snapshot = None

    def undo(self) -> Optional[int]:
        if self._snapshot is None or not self._history:
            return None
        self._maxsim, self._in_pool, self._seeds = self._snapshot
        self._snapshot = None
        last = self._history.pop()
        self._screen_no = last.screen
        self._cache = None
        return last.screen

    def apply(self, row: DecisionRow) -> None:
        if row.undo is not None:
            if not self._history or row.undo != self._history[-1].screen:
                raise ContractError(f"undo row targets screen {row.undo}, "
                                    f"last screen is {self._history[-1].screen if self._history else None}")
            if self.undo() is None:
                raise ContractError(f"undo row for screen {row.undo}: nothing left to undo")
            return
        if row.screen != self._screen_no:
            raise ContractError(f"row is screen {row.screen}, engine is at screen {self._screen_no}")
        if tuple(row.shown) != tuple(self.current_screen()):
            raise ContractError(f"screen {row.screen}: logged tiles differ from the ranking")
        shown, pos, uns = tuple(row.shown), tuple(row.positive), tuple(row.unsure)
        if row.key not in ("T", "R"):
            raise ContractError(f"screen {row.screen}: bad key {row.key!r}")
        on = set(shown)
        if not (set(pos) <= on and set(uns) <= on and not set(pos) & set(uns)):
            raise ContractError(f"screen {row.screen}: positive/unsure inconsistent with shown")
        pos = tuple(i for i in shown if i in set(pos))
        uns = tuple(i for i in shown if i in set(uns))
        if pos != tuple(row.positive) or uns != tuple(row.unsure):
            raise ContractError(f"screen {row.screen}: positive/unsure not in screen order")
        res = self._commit(row.key, shown, pos, uns)
        if res.seed_added != row.seed_added:
            self.undo()
            raise ContractError(f"screen {row.screen}: logged seed differs from the ranking")
