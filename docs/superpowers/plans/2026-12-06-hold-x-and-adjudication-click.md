# Hold-X and adjudication click workflow — Implementation Plan

> **For agentic workers:** you are a Cursor agent working one task. Read `AGENTS.md`, this header, the Global
> Constraints, the Review Focus and your task only. TDD; commit with the task's message; do not push.

**Goal:** X becomes a momentary class swap (hold = other class, release = back) in the dot viewer and the review
window; the adjudication window works like the dot viewer (pick class, hold X, click to save), opens zoomed on the
point, and Ctrl + left-drag pans in both blind windows.

**Architecture:** the shared `_SliceView` in `symsorter/ui/dot_review.py` gains Ctrl-drag pan and a `zoom_on`
helper; `DotReviewDialog` and `AdjudicationDialog` each keep a `_x_held` flag driven by key press/release/focus-out;
the review window gets the same pattern as its existing hold-C, swapping brushes only.

**Tech Stack:** Python 3, PySide6, pytest with `QT_QPA_PLATFORM=offscreen` and `QTest`.

**Specs:** `docs/superpowers/specs/2026-12-06-x-hold-toggle-design.md`,
`docs/superpowers/specs/2026-12-06-adjudication-click-workflow-design.md`.

## Global Constraints

- X: press acts only when `not event.isAutoRepeat()`; release reverts only when `not event.isAutoRepeat()`;
  `focusOutEvent` reverts if held. A tap (press + release) leaves the class exactly as before.
- X is momentary only. There is no latched X anywhere after this change. Shift+X keeps doing nothing in the dot viewer.
- Pan gestures in `_SliceView`: Ctrl + left-drag (new), Alt + left-drag, right-drag, middle-drag. A plain left
  click never pans; a Ctrl/Alt left press never emits `clicked`.
- Defaults: current class `turtle_surface`, previous `turtle_deep` (dot viewer and adjudication).
- Adjudication start view: centred on the point, zoom chosen so 190 image px span the view's shorter side
  (`zoom = min(w, h) / 190`, clamped to the existing zoom limits 0.2–40). F refits the whole slice.
- No change to any file format: `adjudication.jsonl` rows and `review.jsonl` rows are written as now.
- The slice review (X = reject) and Dropcam (X = knock) are not touched.

## Review Focus

1. **X held while the window loses focus (alt-tab), released elsewhere** → class reverts on focus-out; the next
   press works normally. Task 1 `test_x_focus_out_reverts`, Task 2 `test_adj_x_focus_out_reverts`, Task 3
   `test_hold_x_focus_out_reverts`.
2. **Number key / popup pick while X is held** → the pick is permanent; release does not undo it. Task 1
   `test_pick_while_x_held_is_permanent`, Task 2 `test_adj_pick_while_x_held_is_permanent`.
3. **Click while X is held** → stamps / saves the swapped class. Task 1 `test_click_while_x_held_uses_swapped`,
   Task 2 `test_adj_click_while_x_held_saves_swapped`.
4. **Ctrl press that doesn't move** → no dot / no answer saved. Task 1 `test_ctrl_click_places_no_dot`, Task 2
   `test_adj_ctrl_click_saves_nothing`.
5. **D (dot viewer) or a saving click (adjudication) while X is held** → the next slice / point opens on the
   class from before the hold, and release then does nothing. Task 1 `test_advance_while_x_held_restores`, Task 2
   `test_adj_advance_while_x_held_restores`.

---

### Task 1: shared view pan/zoom + dot viewer hold-X and defaults

**Files:**
- Modify: `symsorter/ui/dot_review.py` (`_SliceView` docstring, `mousePressEvent`, new `zoom_on`;
  `DotReviewDialog.__init__`, `keyPressEvent`, new `keyReleaseEvent`/`focusOutEvent`, `_select_class`,
  `_save_and_advance`/`_open_at`)
- Test: `symsorter/tests/test_blind_dot_ui.py` (update any test that relies on latched X)

**Interfaces (Produces, used by Task 2):**
- `_SliceView.zoom_on(x: float, y: float, span_px: float) -> None` — sets `_custom = True`, zoom
  `min(width, height) / span_px` clamped to 0.2–40, offsets so image point (x, y) is at the widget centre.
  If the widget is smaller than 2 px, remember the request and apply it on the next `resizeEvent`/`_ensure_fit`.
- Ctrl + left-drag pans in `_SliceView` (adjudication inherits it through `_AdjView`).
- `DotReviewDialog._x_held: bool`; `_previous` starts as `"turtle_deep"`.

- [ ] **Step 1: Failing tests** in `test_blind_dot_ui.py`:
  - `test_default_previous_is_deep`: fresh dialog → `state.cls == "turtle_surface"`, `ref_cell.previous == "turtle_deep"`.
  - `test_hold_x_swaps_release_reverts`: `QTest.keyPress(dlg, Qt.Key_X)` → cls `turtle_deep`; `keyRelease` → `turtle_surface`.
  - `test_x_autorepeat_ignored`: press, then a `QKeyEvent(KeyPress, Key_X, autorep=True)` sent via `sendEvent` → still `turtle_deep`; release → `turtle_surface`.
  - `test_x_focus_out_reverts`: press X, `dlg.focusOutEvent(QFocusEvent(QEvent.FocusOut))` → `turtle_surface`; a release afterwards changes nothing.
  - `test_click_while_x_held_uses_swapped`: press X, `dlg._on_click(400, 400)`, release → `dots[-1].cls == "turtle_deep"`.
  - `test_pick_while_x_held_is_permanent`: press X, keyClick `Key_3`, release → cls `dugong`.
  - `test_advance_while_x_held_restores`: press X, keyClick `Key_D` → next slice cls `turtle_surface`; release → still `turtle_surface`.
  - `test_ctrl_drag_pans_no_dot`: `QTest.mousePress(view, LeftButton, ControlModifier, p)`, move +40 px, release → `view._ox` changed by 40, `dots == ()`.
  - `test_ctrl_click_places_no_dot`: Ctrl press+release without moving → `dots == ()`.
  - `test_zoom_on_centres_point`: view resized to 600×600, `zoom_on(100, 200, 190)` → `view._widget_point(100, 200)` ≈ (300, 300) within 0.5 px, `view._zoom` ≈ 600/190.
- [ ] **Step 2:** run `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest symsorter/tests/test_blind_dot_ui.py -q` → the new tests FAIL.
- [ ] **Step 3: Implement.** Press X: if not held, `_swap_class()` and set `_x_held`. Release / focus-out: if held, clear and `_swap_class()`. `_select_class` and `_open_at` clear `_x_held` (in `_open_at`, if held, swap back *before* reading `carried`). Ctrl joins Alt in the pan condition of `_SliceView.mousePressEvent`.
- [ ] **Step 4:** the dot UI tests and the full suite pass (`QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q`).
- [ ] **Step 5: Commit** `feat(blind): dot viewer hold-X, deep as default second class, Ctrl-drag pan`

### Task 2: adjudication pick-class-then-click (after Task 1 is merged)

**Files:**
- Modify: `symsorter/ui/adjudication.py`
- Test: `symsorter/tests/test_blind_adjudication_ui.py` (rewrite `test_answer_saves_and_advances`,
  `test_z_back_and_reanswer_last_wins`, `test_n_and_u_answers`, `test_popup_eight_tiles_plain_for_n_and_u`: keys and
  popup now select, a click saves)

**Interfaces:**
- Consumes: `_SliceView.zoom_on`, Ctrl-drag pan, `clicked(float, float)` signal (Task 1).
- `AdjudicationDialog._cls: str` (default `"turtle_surface"`), `_previous: str` (default `"turtle_deep"`),
  `_x_held: bool`; `select(key: str) -> None` (key from `ANSWERS`, no save); `answer(key)` keeps its signature
  and still saves + advances (the click calls `answer(_KEY_OF[self._cls])`).

- [ ] **Step 1: Failing tests:**
  - `test_adj_opens_zoomed_on_point`: dialog shown and resized to 900×900 → `view._widget_point(point.x, point.y)` within 1 px of the view centre and `view._zoom` ≈ `min(view.width(), view.height()) / 190`.
  - `test_adj_default_cell_surface_with_deep`: `ref_cell.lines[0] == "turtle_surface"`, `ref_cell.previous == "turtle_deep"`.
  - `test_adj_key_selects_without_saving`: keyClick `Key_3` → no rows in `adjudication.jsonl`, `ref_cell.lines[0] == "dugong"`.
  - `test_adj_click_saves_and_advances`: emit `view.clicked(300, 300)` → one row with answer `turtle_surface`, index +1.
  - `test_adj_n_then_click_saves_not_animal` (and the same for U → `cant_tell`).
  - `test_adj_class_carries_over`: select 4, click, → the next point's cell shows `ray`.
  - `test_adj_click_while_x_held_saves_swapped`: press X, click → answer `turtle_deep`.
  - `test_adj_advance_while_x_held_restores`: press X, click → next point shows `turtle_surface`; release → unchanged.
  - `test_adj_pick_while_x_held_is_permanent`, `test_adj_x_focus_out_reverts` (as in Task 1).
  - `test_adj_ctrl_click_saves_nothing`: Ctrl left press/release on the view → no rows.
  - `test_adj_popup_selects_without_saving`: popup pick → no row, cell shows the pick.
  - Kept: Z back (now: back, select, click re-answers; last row wins), ring position after zoom, title has no file names.
- [ ] **Step 2:** `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest symsorter/tests/test_blind_adjudication_ui.py -q` → new tests FAIL.
- [ ] **Step 3: Implement.** Connect `view.clicked` to save; `_render_cell` always draws `_cls` with the `_previous` swatch (the same drawing as `DotReviewDialog._render_cell`; the status line still shows the saved answer); `_open_at` calls `view.zoom_on(point.x, point.y, 190)` after `show_point`; X press/release/focus-out as Task 1.
- [ ] **Step 4:** full suite passes.
- [ ] **Step 5: Commit** `feat(blind): adjudication picks a class then clicks, opens zoomed on the point`

### Task 3: review window hold-X (brush only)

**Files:**
- Modify: `symsorter/ui/review_window.py` (`swap_brush` → `hold_swap(on: bool)`; `keyPressEvent` ~1421,
  `keyReleaseEvent` ~1429, `focusOutEvent` ~1438)
- Test: `symsorter/tests/test_review_window.py` (rewrite the latched-X tests near lines 1019–1127 and 1350)

**Interfaces:**
- `ReviewWindow.hold_swap(on: bool) -> None` — sets `_x_held` (no change to the `Brush`
  object) and calls `_brush_changed()`; `brush()` and the header show what `_effective()` gives. Never calls `_activate` or `_strip().select`; `session.active_ref()` and tile order unchanged.
  Rule (Nick): X chooses between the two animals: **held = the alternate animal, released = the default one.** This
  holds while hunting rejects too: held X stamps the alternate animal (`_brushes().previous`); release returns to
  what was in force before (the hunt, or the default animal). So `_effective()` = REJECT if `_reject_held`, else the
  alternate animal if `_x_held`, else REJECT if `_hunting()`, else `_brushes().current`. Held C wins over held X.

- [ ] **Step 1: Failing tests:**
  - `test_hold_x_swaps_brush_only`: two animal brushes set; press X → current brush is the other animal, `session.active_ref().id` and the displayed tile order unchanged; release → original brush.
  - `test_hold_x_tap_no_change`: keyClick X → brush and reference unchanged.
  - `test_hold_x_click_stamps_swapped`: press X, click a tile, release → the tile carries the other animal.
  - `test_hold_x_focus_out_reverts`.
  - `test_hold_x_autorepeat_ignored`.
  - `test_hold_x_and_c_reject_wins`: press C and X, click → reject.
  - `test_hold_x_while_hunting`: in a reject hunt, press X, click → the alternate animal (`_brushes().previous`); release → clicks mark reject again.
- [ ] **Step 2:** `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest symsorter/tests/test_review_window.py -q` → new tests FAIL.
- [ ] **Step 3: Implement** as in Interfaces; delete `swap_brush` and update its callers and docstrings. Update the key help text in the window (if X is listed) to "X (hold): other animal".
- [ ] **Step 4:** full suite passes.
- [ ] **Step 5: Commit** `feat(review): hold X for the other animal brush (momentary, no re-rank)`
