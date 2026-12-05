# Reject as a golden class (short design)

Branch `feat/review-session`, on top of 8a7ad08 (two-colour brush, full coverage).

## Intent

Nick wants to hunt rejects as easily as turtles: sort a flight by "looks like a reject", clear whole
screens with R / A, and never spend time saying *what kind* of reject a tile is.

- **Animal classes stay classes** (turtle, ray, shark, dugong, dolphin...). **Everything else in the
  thumbnails is reject**: waves, benthic, ocean, beach, boat.
- Reject gets its own golden thumbs, preloaded with those non-animal kinds, so it sorts like any class.
- Rejects marked on a screen feed the reject sort the same way stamps feed their label's sort (a
  seed per screen).

Non-goals: no reject sub-types in the log; no change to what a rejected group means downstream.

## Decisions

- **Golden class `reject`** (folder `golden/reject/vN`, manifest class `reject`, every item's label
  is `reject`). The name is reserved: a manifest item labelled `reject` in another class, or with any
  other label in the `reject` class, is refused when references load. Sort `look`, no score band.
- **Reject library v1** is built from Nick's sorted boxes (`sorted_boxes.jsonl`, train+val surveys,
  no LAKE, no GRAV, nothing sealed): the 12 waves v4 items plus k-means picks of benthic (6),
  ocean (4), beach (4), boat (3). The item `reason` records the source kind; the label stays `reject`.
  Classes `waves` and `boat` move out of both golden roots to `~/proj/review/golden_retired/`.
- **Log:** a reject-marked tile is still logged as unstamped (its group rejected); `labels` never
  holds `reject`. When the session's references include the `reject` class, each commit adds a reject
  seed: among the shown tiles whose group was rejected outright, the one least like the reject
  references and earlier reject seeds (the rule stamps already use). It is logged in `seeds_added`
  under the key `reject`. Logs pinned to golden versions without `reject` get no reject seeds, so
  they replay unchanged. A log pinned to `waves`/`boat` stops resuming once those are retired
  (existing "golden version not found" error): move it aside.
- **Brush and reference travel together.** Each of the two brush slots holds (label, reference).
  - Popup pick of a reference: brush = (its label, it); a `reject` reference gives the reject brush.
  - **R**: brush = (reject, the active reference): the sort does not move, so the turtle flow
    "stamp turtles, R, A" keeps the next screen sorted for turtles.
  - **X**: swap the slots; if the new slot's reference is not active, it becomes active and
    re-ranks like a popup pick (unmarked screen at once, else after Enter).
  - Hunting rejects = pick a reject thumb in the popup; X then toggles between the reject sort and
    the class you came from.
  - Open/resume and Z: brush = (active reference's label, or reject for a reject reference; it).

## Approaches considered

1. **Reject as a golden class + engine seeds (chosen):** reuses references, popup, sort switch and
   the per-label seed machinery; the only log change is a new `seeds_added` key.
2. **Reject as a sort-only mode in the window** (no golden class, seeds kept in the window): no
   golden data to build, but seeds would not be logged, so replay could not reproduce the screens.
3. **Keep waves/boat as stamp labels and add a reject sort that unions them:** keeps sub-types,
   which Nick explicitly does not want to spend time on.

## Left to the builder

Thumb choice inside each k-means cluster; the README wording.
