# Dot review: compulsory grid search, and back/forward like Slice review

**Why (Nick):** in the whole-slice view he misses turtles and ends up wheel-zooming and dragging the image around.
A fixed zoomed search does that for every reviewer the same way, so recall is higher and comparable between
reviewers (close to how Oceane searched whole images). He also pressed D (done) by accident and had no way back.

## Behaviour (dot viewer, `symsorter/ui/dot_review.py`)

- **Grid:** the 624 px cell is searched as the Slice review grid: `symsorter.slices.grid.GridSearch(624)` =
  3×3 tiles of 224 px with ≥24 px overlap, offset by the 64 px margin in slice pixels. Each tile is shown zoomed to
  fill the view with a little context around it; the tile's outline is drawn.
- **Opens on tile 1** (not the whole slice). **Tab** next tile, **Shift+Tab** previous, **G** toggles the whole
  slice (seen tiles shaded faintly there). Wheel zoom and pan still work inside a tile; F = back to the current
  tile's view (whole slice when in G).
- **Compulsory:** **D** saves only when all 9 tiles have been seen; otherwise the status line says
  `tiles seen 6/9 — Tab to the next` and nothing is saved. Tab on the last tile goes to the whole slice (G), a final
  look before D.
- Dots can be placed, removed and classed at any zoom (unchanged click rules).
- **← previous slice, → next unfinished slice** (Slice review keys). A slice already saved opens with its saved
  dots and all tiles counted as seen; D saves again (a new line; the newest line for a slice counts). Unsaved
  changes are dropped when moving away with ←/→, as when closing (status line warns once: "unsaved dots — D to
  save, ←/→ again to leave").
- **Row:** `symsorter.dot_review/2` rows gain `"tiles_seen": int` (9 for a grid-complete save; absent in older v2
  rows, read as None). Still the same schema name (development stage, no compatibility needed).

## Adjudication (`symsorter/ui/adjudication.py`)

- **←** back one point (as **Z**), **→** next point. No grid (it opens zoomed on the point already).

## Approaches

1. **Compulsory grid (chosen):** same search for every reviewer; slower (est. 25–40 s a slice vs 10 s median).
2. Optional grid, tiles logged: faster, but reviewer effort differs and recall stops being comparable.
3. Whole-slice view only (today): Nick misses turtles in it.

## Checks (headless)

Opens on tile 1; Tab/Shift+Tab walk 9 tiles in reading order; D refused at 8/9 (no row), saved at 9/9 with
`tiles_seen: 9`; G shows whole slice; click on a zoomed tile lands at the right slice pixel; ← reopens the previous
saved slice with its dots and D re-saves (two rows, newest wins in `load_rows`); → skips done slices; unsaved-dots
warning then leave; adjudication ←/→. Budget note for the analysis plan: re-measure pace on LAKE with the grid.
