"""Review session: binds candidates, embeddings, golden library, decision log and engine."""
from __future__ import annotations

import json
import math
import statistics
from datetime import datetime
from pathlib import Path
from typing import Callable, Collection, Dict, List, Optional, Tuple

from symsorter.outline.frames import FrameResolver
from symsorter.review.contract import (
    ContractError, DecisionRow, append_decision, combined, load_candidates, load_decisions,
    load_embeddings,
)
from symsorter.review.engine import BLEND, ReviewEngine
from symsorter.review.golden import Golden, load_golden
from symsorter.slices.session import LocalSettings, load_local, save_local

REVIEW_LOCAL = "review.local.json"


def load_review_local(root: Path) -> Optional[LocalSettings]:
    return load_local(root, name=REVIEW_LOCAL)


def save_review_local(root: Path, s: LocalSettings) -> None:
    save_local(root, s, name=REVIEW_LOCAL)


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class ReviewSession:
    def __init__(self, flight_dir: Path, cls: str, golden_dir: Path, local: LocalSettings,
                 tiles_for: Optional[Callable[[], Tuple[int, int]]] = None) -> None:
        self.flight_dir = Path(flight_dir)
        self.cls = cls
        self.local = local
        self._tiles_for = tiles_for
        self.candidates = load_candidates(self.flight_dir / "candidates.json")
        ids, tight, context, enc = load_embeddings(self.flight_dir / "embeddings.npz")
        if ids != [c.id for c in self.candidates.items]:
            raise ContractError("embeddings.npz ids do not match candidates.json ids")
        self.golden: Golden = load_golden(Path(golden_dir))
        if self.golden.encoder != self.candidates.encoder or enc != self.candidates.encoder:
            raise ValueError(
                f"encoder mismatch: candidates {self.candidates.encoder!r}, embeddings {enc!r}, "
                f"golden {self.golden.encoder!r}")
        self._emb = combined(tight, context)
        self._by_id = {c.id: c for c in self.candidates.items}
        self.log_path = self.flight_dir / cls / "decisions.jsonl"
        self.summary_path = self.flight_dir / cls / "summary.json"
        self._resolver: Optional[FrameResolver] = None
        self.zoom: Optional[int] = None
        self.grid: Optional[Tuple[int, int]] = None
        self.engine: Optional[ReviewEngine] = None
        self._rows: List[DecisionRow] = []  # surviving (non-undone) screen rows

        rows = load_decisions(self.log_path)
        self._started = bool(rows)
        # ranking weight on the detector score: the log's for a started session, else the golden
        # library's (0 = similarity to the golden set only, e.g. a class the detector wasn't trained on)
        self.blend: float = rows[0].blend if rows else (
            BLEND if self.golden.score_weight is None else self.golden.score_weight)
        self._prov: Optional[Tuple[int, int]] = None
        if rows:
            first = rows[0]
            if first.candidates_version != self.candidates.version:
                raise ContractError("candidates changed since this session started")
            if first.golden_version != self.golden.version:
                raise ContractError("golden library changed since this session started")
            self.grid = first.grid
            self.engine = self._make_engine(first.grid)
            for r in rows:
                self.engine.apply(r)
                if r.undo is not None:
                    self._rows.pop()
                else:
                    self._rows.append(r)
            screens = [r for r in rows if r.undo is None]
            self.zoom = screens[-1].zoom if screens else None
        elif tiles_for is not None:
            self._provisional()

    def _provisional(self) -> None:
        """Before any screen: (re)read tiles_for() and rebuild the provisional engine."""
        g = tuple(self._tiles_for())  # type: ignore[misc]
        if g != self._prov or self.engine is None:
            self._prov = g  # type: ignore[assignment]
            self.engine = self._make_engine(g)  # type: ignore[arg-type]

    def refresh_provisional(self) -> bool:
        """Before the first screen is decided: re-read tiles_for(); True if the grid changed."""
        if self._started or self.grid is not None or self._tiles_for is None:
            return False
        old = self._prov
        self._provisional()
        return self._prov != old

    def _make_engine(self, grid: Tuple[int, int]) -> ReviewEngine:
        cols, rws = grid
        return ReviewEngine([c.id for c in self.candidates.items],
                            [c.score for c in self.candidates.items],
                            self._emb, self.golden.emb, cols * rws, self.blend)

    def _need_engine(self) -> ReviewEngine:
        if self.engine is None:
            raise ValueError("grid not set; call set_grid() before the first screen")
        return self.engine

    def set_grid(self, grid: Tuple[int, int]) -> None:
        if self._started:
            raise ValueError("grid can only be set before the first screen")
        grid = (int(grid[0]), int(grid[1]))
        self.grid = grid
        self._prov = grid
        self.engine = self._make_engine(grid)

    @property
    def done(self) -> bool:
        return self._need_engine().done

    def current_screen(self):
        if not self._started and self.grid is None and self._tiles_for is not None:
            self._provisional()
        eng = self._need_engine()
        return [self._by_id[i] for i in eng.current_screen()]

    def end_screen(self, key: str, selected: Collection[str] = (),
                   unsure: Collection[str] = ()) -> DecisionRow:
        eng = self._need_engine()
        grid = self.grid if self.grid is not None else self._prov
        res = eng.end_screen(key, selected, unsure)
        row = DecisionRow(
            flight=self.candidates.flight, cls=self.cls,
            candidates_version=self.candidates.version, golden_version=self.golden.version,
            blend=self.blend, grid=grid, reviewer=self.local.reviewer, time=_now(),
            screen=res.screen, key=res.key, shown=res.shown, positive=res.positive,
            unsure=res.unsure, seed_added=res.seed_added, zoom=self.zoom)
        try:
            append_decision(self.log_path, row)
        except BaseException:
            eng.rollback()  # the screen stays undecided; no screen number is skipped
            raise
        self.grid = grid
        self._started = True
        self._rows.append(row)
        return row

    def undo(self) -> bool:
        eng = self._need_engine()
        n = eng.undo_target
        if n is None:
            return False
        row = DecisionRow(
            flight=self.candidates.flight, cls=self.cls,
            candidates_version=self.candidates.version, golden_version=self.golden.version,
            blend=self.blend, grid=self.grid, reviewer=self.local.reviewer, time=_now(),
            screen=n, key="Z", shown=(), positive=(), unsure=(), seed_added=None,
            zoom=self.zoom, undo=n)
        append_decision(self.log_path, row)  # logged first: a failed write leaves the screen done
        eng.undo()
        self._rows.pop()
        return True

    def seed_candidates(self):
        eng = self._need_engine()
        return [self._by_id[i] for i in eng.seeds]

    def frame_path(self, c) -> Optional[Path]:
        if self._resolver is None:
            self._resolver = FrameResolver(self.local.survey_roots, strict=True)
        return self._resolver.find(self.candidates.flight, c.frame_stem)

    def write_summary(self) -> dict:
        hist = self._need_engine().history
        by_source: Dict[str, Dict[str, int]] = {}
        shown = pos = uns = 0
        for h in hist:
            for i in h.shown:
                s = by_source.setdefault(self._by_id[i].source,
                                         {"shown": 0, "positives": 0, "unsure": 0})
                s["shown"] += 1
                s["positives"] += i in h.positive
                s["unsure"] += i in h.unsure
            shown += len(h.shown)
            pos += len(h.positive)
            uns += len(h.unsure)
        k = math.ceil(0.1 * len(hist))
        last = sum(len(h.positive) for h in hist[len(hist) - k:]) if k else 0
        times = [datetime.fromisoformat(r.time) for r in self._rows]
        gaps = [(b - a).total_seconds() for a, b in zip(times, times[1:])]
        summary = {
            "flight": self.candidates.flight, "class": self.cls, "reviewer": self.local.reviewer,
            "candidates_version": self.candidates.version,
            "golden_version": self.golden.version,
            "tiles_shown": shown, "positives": pos, "unsure": uns, "rejects": shown - pos - uns,
            "screens": len(hist), "seeds_used": len(self.engine.seeds),
            "positives_last_10pct": last,
            "median_seconds_per_screen": statistics.median(gaps) if gaps else None,
            "by_source": by_source,
        }
        self.summary_path.parent.mkdir(parents=True, exist_ok=True)
        self.summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary
