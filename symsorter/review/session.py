"""Review session: one per flight, across every golden class. Binds candidates, embeddings,
references, the decision log and the group engine; the Qt window drives it."""
from __future__ import annotations

import json
import statistics
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from symsorter.outline.frames import FrameResolver
from symsorter.review.contract import (
    Candidate, ContractError, DecisionRow, append_decision, combined, load_candidates,
    load_decisions, load_embeddings,
)
from symsorter.review.engine import ReviewEngine
from symsorter.review.references import (
    Reference, check_encoders, is_turtle, load_references, ref_specs,
)
from symsorter.slices.session import LocalSettings, load_local, save_local

REVIEW_LOCAL = "review.local.json"
REF_CELLS = 1  # the grid's top-left cell shows the active reference, not a candidate


def min_grid(grid: Tuple[int, int]) -> Tuple[int, int]:
    """A grid with room for the reference cell and at least one tile (1x1 -> 2x1)."""
    cols, rows = max(1, int(grid[0])), max(1, int(grid[1]))
    return (max(cols, 2), rows) if cols * rows < REF_CELLS + 1 else (cols, rows)
OVERLAP_RADIUS_M = 15.0


def load_review_local(root: Path) -> Optional[LocalSettings]:
    return load_local(root, name=REVIEW_LOCAL)


def save_review_local(root: Path, s: LocalSettings) -> None:
    save_local(root, s, name=REVIEW_LOCAL)


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class ReviewSession:
    def __init__(self, flight_dir: Path, golden_root: Path, local: LocalSettings,
                 tiles_for: Optional[Callable[[], Tuple[int, int]]] = None) -> None:
        self.flight_dir = Path(flight_dir)
        self.golden_root = Path(golden_root)
        self.local = local
        self._tiles_for = tiles_for
        self.candidates = load_candidates(self.flight_dir / "candidates.json")
        ids, tight, context, enc = load_embeddings(self.flight_dir / "embeddings.npz")
        if ids != [c.id for c in self.candidates.items]:
            raise ContractError("embeddings.npz ids do not match candidates.json ids")
        self._emb = combined(tight, context)
        self._by_id = {c.id: c for c in self.candidates.items}
        self.log_path = self.flight_dir / "decisions.jsonl"
        self.summary_path = self.flight_dir / "summary.json"
        self._resolver: Optional[FrameResolver] = None
        self.zoom: Optional[int] = None
        self.grid: Optional[Tuple[int, int]] = None
        self.engine: Optional[ReviewEngine] = None
        self._rows: List[DecisionRow] = []  # surviving (non-undone) screen rows

        rows = load_decisions(self.log_path)
        self._started = bool(rows)
        first = rows[0] if rows else None
        if first is not None and first.candidates_version != self.candidates.version:
            raise ContractError("candidates changed since this session started")
        if first is not None and first.sort is None:
            raise ContractError("log started before the reference cell (no 'sort'): "
                                "move decisions.jsonl aside and start again")
        # a started log pins the golden versions it began with (FileNotFoundError if one is gone)
        # the references are the logged classes only; a class added since is not even read
        self.refs, self.golden_versions = load_references(
            self.golden_root, first.golden_versions if first else None,
            pinned_only=first is not None)
        if not self.refs:
            raise ValueError(f"no golden references under {self.golden_root}")
        if first is not None:
            if self.golden_versions != first.golden_versions:
                raise ContractError("golden library changed since this session started")
        check_encoders(self.candidates.encoder, enc, self.golden_root, self.golden_versions)
        self._by_ref = {r.id: r for r in self.refs}
        scores = np.array([np.nan if c.score is None else c.score for c in self.candidates.items])
        self._specs = ref_specs(self.refs, self._emb, scores)
        turtle = [r for r in self.refs if is_turtle(r)]
        self._active_id: str = (turtle or self.refs)[0].id
        self._sorts: Dict[str, str] = {}  # sorts set before the engine exists / across rebuilds
        self._prov: Optional[Tuple[int, int]] = None
        if first is not None:
            self.grid = first.grid
            self.engine = self._make_engine(first.grid)
            for r in rows:
                self.engine.apply(r)
                if r.undo is not None:
                    self._rows.pop()
                else:
                    self._rows.append(r)
            self._active_id = self.engine.active
            screens = [r for r in rows if r.undo is None]
            self.zoom = screens[-1].zoom if screens else None
        elif tiles_for is not None:
            self._provisional()

    # --- grid / engine ----------------------------------------------------------------------

    def _provisional(self) -> None:
        """Before any screen: (re)read tiles_for() and rebuild the provisional engine."""
        g = min_grid(tuple(self._tiles_for()))  # type: ignore[misc,arg-type]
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
        eng = ReviewEngine([c.id for c in self.candidates.items],
                           [c.score for c in self.candidates.items], self._emb,
                           [c.group for c in self.candidates.items], self._specs,
                           max(1, cols * rws - REF_CELLS), self._active_id)
        for cls, sort in self._sorts.items():
            eng.set_sort(cls, sort)
        return eng

    def _need_engine(self) -> ReviewEngine:
        if self.engine is None:
            raise ValueError("grid not set; call set_grid() before the first screen")
        return self.engine

    def set_grid(self, grid: Tuple[int, int]) -> None:
        if self._started:
            raise ValueError("grid can only be set before the first screen")
        grid = min_grid(grid)
        self.grid = grid
        self._prov = grid
        self.engine = self._make_engine(grid)

    # --- state ------------------------------------------------------------------------------

    @property
    def done(self) -> bool:
        return self._need_engine().done

    def active_ref(self) -> Reference:
        return self._by_ref[self.engine.active if self.engine is not None else self._active_id]

    def set_active(self, ref_id: str, now: bool = False) -> None:
        """Rank the next screen by this reference; the screen on view stays. With ``now`` the
        screen on view is ranked again by it (for a screen with no marks: nothing is logged)."""
        if ref_id not in self._by_ref:
            raise ValueError(f"unknown reference {ref_id!r}")
        if self.engine is not None:
            self.engine.set_active(ref_id)
            if now:
                self.engine.rerank()
        self._active_id = ref_id

    def sort_of(self, cls: str) -> str:
        if self.engine is not None:
            return self.engine.sort_of(cls)
        if cls in self._sorts:
            return self._sorts[cls]
        return next(r.sort for r in self.refs if r.cls == cls)

    def active_sort(self) -> str:
        return self.sort_of(self.active_ref().cls)

    def set_sort(self, cls: str, sort: str, now: bool = False) -> None:
        """Rank this class's next screens by ``sort`` (high | low | look); the screen on view
        stays. With ``now`` the screen on view is ranked again (for a screen with no marks)."""
        if not any(r.cls == cls for r in self.refs):
            raise ValueError(f"unknown class {cls!r}")
        if self.engine is not None:
            self.engine.set_sort(cls, sort)
            if now:
                self.engine.rerank()
        self._sorts[cls] = sort

    def current_screen(self) -> List[Candidate]:
        if not self._started and self.grid is None and self._tiles_for is not None:
            self._provisional()
        return [self._by_id[i] for i in self._need_engine().current_screen()]

    def members(self, cid: str) -> List[Candidate]:
        """Every sighting of cid's group in photo order (frame_index, then stem)."""
        out = [self._by_id[i] for i in self._need_engine().members(cid)]
        return sorted(out, key=lambda c: (c.frame_index is None, c.frame_index or 0, c.frame_stem))

    def is_decided(self, cid: str) -> bool:
        return self._need_engine().is_decided(cid)

    def candidate(self, cid: str) -> Candidate:
        return self._by_id[cid]

    def seed_candidates(self) -> Dict[str, List[Candidate]]:
        return {label: [self._by_id[i] for i in ids]
                for label, ids in self._need_engine().seeds.items()}

    def frame_path(self, c: Candidate) -> Optional[Path]:
        if self._resolver is None:
            self._resolver = FrameResolver(self.local.survey_roots, strict=True)
        return self._resolver.find(self.candidates.flight, c.frame_stem)

    # --- decisions --------------------------------------------------------------------------

    def commit(self, labels: Dict[str, str], unsure: Sequence[str] = (),
               single_rejects: Sequence[str] = (),
               how: Optional[Dict[str, str]] = None) -> DecisionRow:
        eng = self._need_engine()
        grid = self.grid if self.grid is not None else self._prov
        res = eng.commit(labels, unsure, single_rejects)
        row = DecisionRow(
            flight=self.candidates.flight, candidates_version=self.candidates.version,
            golden_versions=dict(self.golden_versions), blend=res.blend, grid=grid,
            reviewer=self.local.reviewer, time=_now(), screen=res.screen, key="Enter",
            active_ref=res.active_ref, active_range=res.active_range, shown=res.shown,
            labels=res.labels, unsure=res.unsure, single_rejects=res.single_rejects,
            carried=res.carried, seeds_added=res.seeds_added, zoom=self.zoom, sort=res.sort,
            how=None if how is None else dict(how))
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
        ref = self.active_ref()
        row = DecisionRow(
            flight=self.candidates.flight, candidates_version=self.candidates.version,
            golden_versions=dict(self.golden_versions), blend=float(ref.score_weight),
            grid=self.grid, reviewer=self.local.reviewer, time=_now(), screen=n, key="Z",
            active_ref=ref.id, active_range=None, shown=(), labels={}, unsure=(),
            single_rejects=(), carried={}, seeds_added={}, zoom=self.zoom, undo=n,
            sort=self.active_sort())  # sort active when Z was pressed; not used by replay
        append_decision(self.log_path, row)  # logged first: a failed write leaves the screen done
        eng.undo()
        self._rows.pop()
        return True

    # --- summary ----------------------------------------------------------------------------

    def _group_key(self, c: Candidate) -> str:
        return c.group if c.group is not None else f"_own:{c.id}"

    def _group_mean(self, cid: str) -> Optional[Tuple[float, float]]:
        pts = [(m.e, m.n) for m in self.members(cid) if m.e is not None and m.n is not None]
        if not pts:
            return None
        return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))

    def _between_lines(self, turtle_ids: List[str], total: int) -> dict:
        pos: List[Tuple[Optional[int], Tuple[float, float]]] = []
        for cid in turtle_ids:
            m = self._group_mean(cid)
            if m is not None:
                pos.append((self._by_id[cid].line, m))
        out: dict = {"radius_m": OVERLAP_RADIUS_M}
        lacking = len(turtle_ids) - len(pos)
        if lacking:
            out["note"] = (f"{lacking} of {len(turtle_ids)} turtle groups have no position and "
                           f"are left out of the between-line check")
        if not pos:
            return out
        near = 0
        for i, (li, (ei, ni)) in enumerate(pos):
            near += any(j != i and lj != li and np.hypot(ej - ei, nj - ni) <= OVERLAP_RADIUS_M
                        for j, (lj, (ej, nj)) in enumerate(pos))
        repeats = near // 2  # a pair of groups is one animal seen from two lines
        out["max_possible_repeats"] = repeats
        out["range"] = [total - repeats, total]
        return out

    def turtle_group_ids(self) -> List[str]:
        """Shown sightings stamped with a label of a `turtle` reference: one per turtle group."""
        turtle_labels = {r.label for r in self.refs if is_turtle(r)}
        return [cid for h in self._need_engine().history
                for cid, label in h.labels.items() if label in turtle_labels]

    def write_summary(self) -> dict:
        eng = self._need_engine()
        hist = eng.history
        by_label: Dict[str, Dict[str, int]] = {}
        shown = carried = n_unsure = 0
        seen: set = set()          # distinct sightings shown on a screen or rejected on their own
        rejected_singles: set = set()  # sightings rejected on their own (not groups)
        turtle_ids = self.turtle_group_ids()
        by_line: Dict[str, int] = {}
        for cid in turtle_ids:
            line = str(self._by_id[cid].line)
            by_line[line] = by_line.get(line, 0) + 1
        for h in hist:
            shown += len(h.shown)
            carried += len(h.carried)
            n_unsure += len(h.unsure)
            seen.update(h.shown)
            seen.update(h.single_rejects)
            rejected_singles.update(h.single_rejects)
            for cid, label in h.labels.items():
                b = by_label.setdefault(label, {"groups": 0, "seen": 0, "carried": 0})
                b["groups"] += 1
                b["seen"] += 1
            for cid, fate in h.carried.items():
                if fate in by_label:
                    by_label[fate]["carried"] += 1
        groups = {self._group_key(c) for c in self.candidates.items}
        positioned: Dict[str, bool] = {}
        for c in self.candidates.items:
            k = self._group_key(c)
            positioned[k] = positioned.get(k, False) or (c.e is not None and c.n is not None)
        times = [datetime.fromisoformat(r.time) for r in self._rows]
        gaps = [(b - a).total_seconds() for a, b in zip(times, times[1:])]
        summary = {
            "flight": self.candidates.flight, "reviewer": self.local.reviewer,
            "candidates_version": self.candidates.version,
            "golden_versions": dict(self.golden_versions),
            "screens": len(hist), "tiles_shown": shown,
            "groups_decided": len(groups) - eng.groups_left,
            "sightings_seen": len(seen), "sightings_carried": carried,
            "by_label": by_label,
            "turtle_groups_by_line": by_line, "turtle_groups": len(turtle_ids),
            "turtle_between_lines": self._between_lines(turtle_ids, len(turtle_ids)),
            "single_rejects": len(rejected_singles),
            "unsure_groups": n_unsure,
            "no_pose_groups": sum(1 for ok in positioned.values() if not ok),
            "seconds_per_screen": statistics.median(gaps) if gaps else None,
        }
        self.summary_path.parent.mkdir(parents=True, exist_ok=True)
        self.summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary
