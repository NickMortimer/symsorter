# Slice grid search Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enforced 224 px grid search in the slice reviewer: C refused until every tile was seen.
**Architecture:** Qt-free tile maths + seen-state class in `symsorter/slices/grid.py`; the canvas
gains `set_grid` / `zoom_to_rect`; the dialog wires Tab/Shift+Tab/G and gates complete.
**Tech Stack:** Python, PySide6, pytest (headless, QT_QPA_PLATFORM=offscreen).
**Spec:** docs/superpowers/specs/2026-11-30-slice-grid-search-design.md

## Global Constraints
- Tile 224 px, overlap ≥ 24 px; 624 → offsets (0, 200, 400) per axis, 9 tiles, reading order.
- A tile is seen only when shown with the image on the canvas.
- Complete (C and "Save as complete") refused until all tiles seen; reject/skip not gated.
- review.jsonl format unchanged.

## Review Focus
- Image still loading when a tile is shown → not seen until the image arrives (test in Task 2).
- Re-centre moves the slice → seen state resets (test in Task 2).
- Unsaved-edits prompt "Save as complete" must not bypass the gate (test in Task 2).
- Tab must step tiles, not move keyboard focus to a button (test in Task 2, via canvas key click).
- Slice smaller than 224 (edge case) → a single tile (test in Task 1).

### Task 1: Tile maths and GridSearch state
**Files:** Create `symsorter/slices/grid.py`; Test `symsorter/tests/test_slice_grid.py`
**Produces:** `tile_offsets(size:int, tile:int=224, overlap:int=24) -> list[int]`;
`grid_tiles(size, tile=224, overlap=24) -> list[tuple[int,int,int,int]]` (l,t,r,b relative to the
slice origin, reading order); `class GridSearch(size)` with `tiles`, `current: Optional[int]`
(None = whole slice), `seen: set[int]`, `step(d:int)` (cycles tile0..last → None → tile0),
`toggle_overview()`, `mark_seen()`, `done: bool`, `count_seen: int`.
- Tests: `tile_offsets(624) == [0,200,400]`; `tile_offsets(100) == [0]` with tile clipped to 100;
  9 tiles cover the slice; step cycles; mark_seen at current None is a no-op; done after 9 marks.

### Task 2: Canvas overlay + dialog wiring
**Files:** Modify `symsorter/ui/outline_dialog.py` (OutlineCanvas `set_grid(tiles, current, seen)`,
`zoom_to_rect(l,t,r,b)`), `symsorter/ui/slice_review.py`; Test `symsorter/tests/test_slice_review_ui.py`
- Dialog kwarg `grid_required: bool = True`; existing tests' helper passes False.
- Tests: new slice opens on tile 0 and marks it seen (sync load); C refused with status
  "Grid search" until 9 Tabs; Tab via `QTest.keyClick(dlg.canvas, Qt.Key_Tab)`; Shift+Tab goes back;
  async: tile not seen before load; recentre resets seen; leave-prompt save refused when not done.
- Update HELP and README Slice review section. Commit and push.
