# Slice review: enforced grid search

**Intent.** Nick wants every slice searched the same way for unmarked turtles, so a "complete"
slice means the same thing every time. Definition of done: every grid tile has been looked at.

**Design (approved 2026-11-30).**
- Each slice is covered by 224 px tiles in reading order. 624 is not a multiple of 224, so tiles
  overlap (624: 3×3 at offsets 0/200/400, 24 px overlap). Positions come from a pure function.
- A slice opens on the whole slice (changed at Nick's request after first try); the first Tab zooms to tile 1. Tab = next tile, Shift+Tab = previous. Tab past the last tile
  zooms out to the whole slice; G toggles whole-slice view / current tile.
- A tile counts as seen only once it has been shown with the image loaded. Seen tiles are shaded,
  the current tile is outlined, the title shows tile k/9 and seen n/9.
- **C (complete) is refused until all tiles are seen**, including "Save as complete" in the
  unsaved-edits prompt. Reject and Skip are not gated.
- Seen state resets when the slice changes or is re-centred (the tiles move). It is GUI-only:
  review.jsonl is unchanged, so marine_objects is unaffected.

**Approaches.** Overlapping 224 tiles (picked: keeps Nick's size; edge turtles appear whole in one
tile) vs. 3×3 of 208 (no overlap). Enforced vs. reminder: Nick chose enforced.

**Left to the builder.** Colours, zoom padding, key for the overview toggle (G).
