# Hold X to swap animal class (momentary)

**Why:** reviewers flick between two close classes (mainly turtle deep / surface) for one or two clicks. A latched
toggle means remembering to press X again; a momentary one can't be left in the wrong state.

## Behaviour (both windows)

- **X down** (auto-repeat ignored): the other class becomes the active one. Clicks while X is held stamp it.
- **X up**, or the window losing focus while X is down: back to the class you had before.
- A quick tap has no lasting effect. Permanent class changes stay with the popup / reference strip / number keys.
- The header, brush band and reference cell show the class actually in use while X is held, so the reviewer
  can see the swap.

## Dot viewer (`symsorter/ui/dot_review.py`)

- Down: current and previous trade places (existing `_swap_class`); up / focus-out: trade back.
- Picking a class (number key or popup) while X is held makes that pick permanent and ends the hold: release
  then does nothing.
- D (save and advance) while held: the next slice opens with the class you had before the hold.

## Review window (`symsorter/ui/review_window.py`)

- Down: swap the two animal **brushes only**. The active reference and the sort do not change (no
  `_activate`, no re-rank) — Nick: "all it does is toggle the taxa class so no the sort does not change".
- Up / focus-out: swap back. Same press/release/focus-out pattern as hold-C.
- Held C (reject) wins over held X while both are down. While hunting rejects, holding X stamps the alternate animal
  brush; release returns to hunting.

## Not changed

Slice review (X = reject) and Dropcam (X = knock) don't switch animals and keep their X.

## Approaches considered

1. **Momentary swap in each window's key handlers (chosen):** small, matches hold-C, no shared state.
2. Keep the latched toggle and add a separate hold key: two ways to do one thing; rejected.
3. Brush and reference swap in the review window, with the sort held: the reference cell flickers each press for no
  gain; Nick ruled it out.

## Tests

Headless (`QT_QPA_PLATFORM=offscreen`) key press/release events: hold → swapped class stamped; release →
reverted; auto-repeat presses don't double-swap; focus-out reverts; tap leaves state unchanged; review window
active reference id and tile order unchanged across a hold; pick-while-held is permanent (dot viewer). Docs:
update README and the instructions artifact wherever X is described as a toggle.
