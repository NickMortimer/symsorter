# Adjudication: same pick-class-then-click workflow as the dot viewer

**Why (Nick):** the judge picks a class, so it should be the same workflow as the dot viewer: reference cell
thumbnail, X, click. One habit for both tools; less to learn, fewer slips.

## Adjudication window (`symsorter/ui/adjudication.py`)

- **Opens zoomed on the point:** centred on the ring, scaled so about 190 px of image fills the view (about 4x the
  fitted view). Wheel zoom from there; **F** fits the whole slice.
- **Reference cell is never blank:** it shows the current class (default `turtle_surface`) with the previous class
  as the small swatch (default `turtle_deep`), exactly like the dot viewer. The cell, the popup, keys 1–6, N and U
  **select** the class; they no longer save on their own.
- **Hold X:** momentary swap with the previous class (as in `2026-12-06-x-hold-toggle-design.md`).
- **Left click on the image saves the current class as the answer** for the point and moves to the next one. The
  point is fixed (the ring), so the click position is not recorded; a click outside the image does nothing.
- The class and previous class carry over from point to point, like the dot viewer.
- **Z** goes back one point, as now. The status line shows the saved answer for a point you've gone back to.

## Panning (adjudication window and dot viewer)

- **Ctrl + left-drag pans** (added). Right-drag, middle-drag and Alt + left-drag keep panning. A plain left click is
  always the action (place a dot / save the answer). Mac: Qt maps the Cmd key to `ControlModifier`, so Cmd-drag
  pans there; the existing Ctrl/Alt/Meta key-filter in `keyPressEvent` is unaffected.

## Dot viewer (`symsorter/ui/dot_review.py`)

- Starts with `turtle_deep` as the previous class so hold-X works from the first slice.

## Approaches considered

1. **Same workflow as the dot viewer (chosen, Nick).**
2. Keys answer at once, the cell is only a reminder: two different habits across the tools.
3. Enter saves the class shown: an extra key, and still different from the dot viewer.

Known trade-off: a default class can nudge the answer (anchoring). Accepted: the judge still has to click, and the
default is the commonest disputed class.

## Tests (headless)

Opens centred on the point at about 190 px across; Ctrl-drag pans without saving; plain click saves the current
class and advances; keys and popup select without saving; N/U then click saves not_animal / cant_tell; class carries
over; default cell shows turtle_surface with turtle_deep swatch; Z back still works; dot viewer Ctrl-drag pans
without placing a dot. Update the instructions artifact's adjudication steps.
