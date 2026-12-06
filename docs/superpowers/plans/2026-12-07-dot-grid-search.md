# Dot review grid search and back/forward — Implementation Plan

> **For agentic workers:** you are a Cursor agent working one task. Read `AGENTS.md`, this header, the Global
> Constraints, the Review Focus and the task. TDD; commit with the task's message; do not push.

**Goal:** compulsory 3×3 grid search per slice in the dot viewer, ←/→ between slices (re-save a done slice), and
←/→ in adjudication.

**Architecture:** reuse the Qt-free `symsorter.slices.grid.GridSearch` for tile state; `_SliceView` gets a
`show_rect(x0, y0, x1, y1)` view helper and a tile outline / seen-shading overlay; `DotReviewDialog` drives it.
`DotState` can start from a saved row.

**Tech Stack:** Python 3, PySide6, pytest offscreen.

**Spec:** `docs/superpowers/specs/2026-12-07-dot-grid-search-design.md`.

## Global Constraints

- Grid: `GridSearch(624)` (tile 224, overlap 24 → 9 tiles), tile coordinates offset by `margin_px` (64) to slice
  pixels. Tile view = the tile plus 16 slice px of context on each side, fitted to the view, centred.
- A slice opens on tile index 0 (`grid.current = 0`, counted seen). Tab → next tile (marks seen); on the last tile
  Tab → whole slice. Shift+Tab → previous tile. G toggles whole slice ↔ current tile. F → refit the current view
  (tile or whole). Wheel/drag unchanged.
- D saves only if `grid.count_seen == len(grid.tiles)`; else status `tiles seen k/9 — Tab to the next`, no row.
- Rows: `DotRow.tiles_seen: int | None`, written as `"tiles_seen"`; loader accepts rows without it (None).
- ← previous slice index (stop at 0); → next index whose slice has no row (stop at the done screen if none).
  A slice with a saved row opens with that row's dots and every tile seen. Leaving a slice with unsaved changes:
  first ←/→ only sets the status `unsaved dots — D to save, ←/→ again to leave`; a second press leaves.
- Hold-X, hold-class rules and Ctrl-drag pan stay as they are.
- Adjudication: ← = `back()`, → = next point index (stop at the done screen); no saving on ←/→.

## Review Focus

1. **Click on a zoomed tile** lands on the right slice pixel. `test_click_in_tile_maps_to_slice_px`.
2. **← to a done slice, D, reopen** → two rows for that slice, `load_rows` returns the newest.
   `test_resave_done_slice_newest_wins`.
3. **D at 8/9 tiles** → no row, status says 8/9. `test_d_refused_until_all_tiles`.
4. **Moving away with unsaved dots** → first press warns and stays, second leaves, nothing saved.
   `test_unsaved_warns_then_leaves`.
5. **Older v2 row without tiles_seen** loads (None). `test_row_without_tiles_seen_loads`.

---

### Task 1: grid search, back/forward, adjudication arrows

**Files:** Modify `symsorter/blind/dots.py` (`DotRow.tiles_seen`, `DotState.from_row(row)` classmethod or
`DotState(sid, dots=...)`, `row(..., tiles_seen)`), `symsorter/ui/dot_review.py`, `symsorter/ui/adjudication.py`;
Test `symsorter/tests/test_blind_dots.py`, `symsorter/tests/test_blind_dot_ui.py`,
`symsorter/tests/test_blind_adjudication_ui.py`.

**Interfaces:**
- `_SliceView.show_rect(x0: float, y0: float, x1: float, y1: float) -> None` (sets `_custom`, zoom
  `min(w/(x1-x0), h/(y1-y0))` clamped 0.2–40, centred); `_SliceView.set_grid(tiles_px: list[tuple], current:
  int | None, seen: set[int])` for the overlay (outline current tile; in whole view shade seen tiles faintly).
- `DotReviewDialog.grid: GridSearch`; `_show_tile()`, `_next_tile()`, `_prev_tile()`, `_toggle_whole()`,
  `_go(index)`.

- [ ] **Step 1: Failing tests:** the five Review Focus tests, plus `test_opens_on_tile_0`;
  `test_tab_walks_nine_tiles_then_whole`; `test_shift_tab_back`; `test_g_toggles_whole`;
  `test_d_saves_with_tiles_seen_9`; `test_right_skips_done_slices`; `test_left_stops_at_first`;
  `test_adj_left_right_move_points` (no rows written). Update existing dot-UI tests that press D straight away
  (walk the tiles first with a small helper `_see_all(dlg)`).
- [ ] **Step 2:** `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest symsorter/tests/test_blind_dot_ui.py
  symsorter/tests/test_blind_dots.py symsorter/tests/test_blind_adjudication_ui.py -q` → new tests FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** full suite passes (`QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q`).
- [ ] **Step 5: Commit** `feat(blind): dot review compulsory grid search, ←/→ between slices; adjudication ←/→`
