# Grid loupe: Option + wheel for a closer look inside a thumbnail

**Why:** when sorting depth (turtle_surface / shallow / deep) the call rests on shell colour, a shadow, or lensing
on the seabed. In the main grid the tile is small, and the existing size and crop steps change every tile at once.
Nick wants a closer look inside one thumbnail without leaving the grid or losing his place.
Chosen over (B) smoothly cropping every tile and (C) opening a single-thumbnail viewer.

## Behaviour

- Hold **Option/Alt** (either key) with the pointer over a tile: the loupe opens at once, no wheel needed. A plain
  wheel still scrolls the grid.
- The **wheel zooms** while Alt is held: 1x shows the whole thumbnail, up to 6x. Default 2x. Kept for the session.
- **Pan = move the pointer.** The loupe follows the pointer around the tile. No drag, because drag already
  paints and selects in the grid. (The grid needs mouse tracking on; Qt otherwise only sends moves while a
  button is down.)
- Alt may be pressed before the pointer reaches the tile: moving onto a tile with Alt held opens it.
- Alt is detected from key events at application level for both Alt keys (left Alt, and right Alt where the
  layout sends AltGr), not from the wheel's modifiers alone. When the loupe is shown the Alt press and release
  are consumed so the menu bar (its menus use &-mnemonics) does not take focus.
- The loupe is the outline canvas size (720 px, `DEFAULT_DISPLAY_SIZE`), reduced to fit the screen. It is
  placed beside the tile on the side with most room, so it never covers the tile under the pointer, and is kept
  on screen.
- Releasing Option, leaving the tile, or leaving the grid closes it. It ignores clicks (transparent to input).
- Display only: no label, stamp, selection or log is touched.

## Source pixels

The loupe reads the thumbnail file from disk (`folder/<filename>`), not the grid icon, so it shows every pixel
the file has. Thumbnails are 256 px: beyond 2x it is upscaled (smooth), not sharper. Last 32 images are cached.

## Non-goals

Showing the original frame (needs survey roots); changing the existing size/crop steps; the taxa-key
assignment in the outline tool (separate design).

## Code

- `symsorter/ui/grid_loupe.py`: pure helpers `loupe_source_rect`, `place_loupe`; `GridLoupe` event filter on the
  grid viewport (installed next to `GridOutlinePromptFilter`).
- `symsorter/image_browser.py`: create and install it.
- `tests/test_grid_loupe.py`: helper maths and an offscreen Option+wheel open/close.

## Calls made by the builder (not by Nick)

Zoom range and default; pointer-move pan; Option/Alt only (both keys; opens on hover) (Ctrl+wheel is the macOS screen zoom, Shift+wheel
scrolls sideways); session-only zoom memory; 32-image cache.
