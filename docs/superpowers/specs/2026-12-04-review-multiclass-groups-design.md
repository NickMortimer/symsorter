# Review session v2: all classes in one pass, one tile per animal (design)

**Date:** 2026-12-04
**Status:** for Nick's approval (keys and exploded view agreed 4 December)
**Builds on:** [2026-12-04-review-session-design.md](2026-12-04-review-session-design.md) (v1, branch `feat/review-session`). Everything in v1 stays unless this document changes it.
**Evidence:** deepthinker `~/proj/review/cluster_test/` (clustering, size), `~/proj/georef_check/score_repeat.py` (score of repeat sightings).

## Why

The v1 session works but is slow and single-class. LAKE has 16,383 candidates (run C, score ≥ 0.2), about 340 screens, and a waves or people pass means a second full session over the same tiles. Nick wants to get through a flight much faster, with one pass that labels everything we study, and **the number of turtles** is what matters now.

Two facts make a faster review possible:

- **Each animal shows up in 3–5 overlapping photos**, so most of the work is re-deciding the same turtle or the same rock.
- **A turtle only needs one good sighting.** On LAKE, the scores of one turtle's sightings vary almost as much as scores across all turtles (97% of score variance is within an animal; deep turtles' sightings span a median 0.24, surface 0.06). Of 93 turtles with two or more sightings, none has all its sightings below 0.5. So the group's best sighting stands for the animal.

## Goals

1. **One window per flight for all classes.** The strip at the top holds reference pictures from every class's golden library, each with its label underneath (e.g. `turtle_deep`, `turtle_surface`, `waves`, `human`). A class may have several references, each with its own label: that is how deep and surface come out of the review.
2. **Clicking a reference makes it active.** The active reference sets the label that clicks stamp and steers the order of the queue.
3. **Stamping.** Clicking a tile stamps it with the active label: the blue veil plus the label in large letters (e.g. TURTLE DEEP). The stamp disappears while the pointer is over the tile, which shows the plain zoomed tile, as now. One screen can carry several labels: stamp some tiles, click another reference, stamp others.
4. **Keys and clicks** (Nick, 4 December):

   | Action | How |
   |---|---|
   | stamp / unstamp a tile with the active label | click |
   | stamp a range of tiles (reading order, from the last clicked) | Shift-click |
   | look at the whole group; reject single sightings | right-click (two-finger click on a Mac) opens the group; click a sighting there to mark it ✕ |
   | mark a tile unsure | U with the pointer over it |
   | clear every stamp, unsure mark and ✕ on the screen | Delete |
   | commit the screen | Enter, or double-click anywhere on the grid (the double-click's first click does not stamp: same as Enter) |
   | undo the last screen | Z |

   **Enter** commits: stamped tiles get their labels, every unstamped tile is rejected ("nothing we're studying"; rocks are not a class), then the next screen comes up. **Space** (boxes), **+/−** and hover zoom stay. **T** and **R** are retired.
5. **Groups: one tile per animal.** Candidates that are the same object in consecutive photos of one flight line form a group (built on deepthinker, see §Groups). The queue shows each group once, as its highest-scoring sighting.
   - A stamp on that tile labels **every sighting in the group** ("carried", recorded as such).
   - An unstamped (rejected) tile rejects **the whole group**.
   - **Exploded view** (right-click a tile): every sighting of the group side by side in photo order, no scores; Esc or a click outside closes it. Display only, except that clicking a sighting there marks it ✕, **"reject this sighting only"**: on commit that sighting is rejected and the rest of the group goes back to the queue with its next-best sighting as the tile. If the ✕ is on the shown sighting itself and the tile is unstamped, only that sighting is rejected, not the group. *(My call.)*
6. **Order.** Detector score first, then DINO similarity, as v1 (80/20 blend), with similarity measured to the **active reference** and the seeds the session has added for that label. The cosine for a group uses its shown (highest-scoring) sighting.
7. **Confidence range per reference.** Each non-turtle reference has a detector-score range; while it is active, only tiles whose score is inside the range come up (the rest stay in the queue). Turtle references have no range: turtles are the case where we want them all.
8. **The chase stays.** After each committed screen, for each label stamped on it, the least-similar stamped tile (its shown sighting) joins that label's seeds.
9. **The count.** The summary reports turtles as **groups labelled turtle** per flight line, by label, with carried sightings counted inside their group. Groups are within a flight line, so an animal seen again from the next line can be counted twice; the summary says so and gives the between-line range from the grouping method (`group_sightings.py`'s `line_overlap`).

## Non-goals

- **Training export of carried sightings.** A carried sighting was never looked at; it never goes to training. Only shown tiles (stamped or rejected) are training labels. A group with an extra rock in it still counts as one turtle; that rock is simply never exported.
- Merging groups across flight lines (counted separately and reported as a range, per the grouping method).
- Size gating and a new score floor (Open 2).
- Several reviewers on one flight at once (as v1).
- Showing detector scores or coordinates on tiles (as v1).

## Anti-goals

- A shown tile that leaves the queue without a decision, or any decision on a tile that wasn't on the screen being committed, other than carried group labels, which are always marked carried.
- **Two candidates from one photo in one group.** A rock and a turtle in the same photo are always two groups, however close.
- A carried label in training data.
- Coordinates in the UI, the summary, or chat (positions live only in candidates.json).

## Constraints

- **Formats change:** `candidates.json` gains group fields and `decisions.jsonl` becomes per-flight v2. marine_objects reads both, so post a NOTE with both schemas on the board before building. The v1 test logs on the laptop are retired (they were tests, Nick 2026-12-04).
- Logic stays out of widgets: the engine (`symsorter/review/`) holds groups, labels, ranges, seeds and decisions, with pytest coverage; the window draws and forwards clicks and keys. Qt tests run headless.
- Grouping needs camera pose and georeferencing, which run on deepthinker in the builder. The laptop never needs pose, pyproj or survey metadata.
- Sealed surveys: the builder refuses them as in v1.

## Approaches considered

| | Approach | Trade-off |
|---|---|---|
| **A (picked)** | Extend the v1 session to several labels: one session and one log per flight; the strip loads every class's references; groups come from the builder | Keeps the chase, view-once, undo, resume, sync and the link to detector candidates; costs a new log format (v2) and a board NOTE |
| B | Keep one log per class and write each stamped tile to its class's log, unstamped as rejects | No format change, but one screen becomes rows in several files that must agree; undo, resume and "shown once" have to be checked across logs |
| C | Classic SymSorter sorting (classifications.json with classes) | Labels like `turtle_deep` already work there, but it loses the chase, view-once and the decision log that make counts defensible |

Nick picked A on 4 December.

## Decided

### References and the strip

- The strip loads the newest version of every `golden/<class>/v<N>/` (or, on resume, the versions the log started with). Each reference shows its picture and its **label** under it.
- **Label** = the reference's `label` field in the manifest, else `<class>`. `finalise` and the golden build scripts gain a per-item `label`. *(My call.)*
- **Libraries for day one** (built on deepthinker as part of this plan, picked by Claude as turtle v2 was, Nick reviews them in the strip): `turtle/v3` with `turtle_deep` and `turtle_surface` references (view from `thumb_roi.csv` / the slice reviews; train side, no GRAV), and `waves/v2` = waves v1 with `"score_range": "auto"`. A `human` library is not in day one: there is no open-survey source of human crops yet (LAKE's human marks can't be used; it is the pipeline-test survey). *(My call.)*
- **Range** = the reference's `score_range: [lo, hi]` in the manifest; `"auto"` (the default for every class except `turtle`) = the middle 80% of detector scores of the 50 candidates most similar to the reference, computed when the session opens. Turtle libraries have no range (`"score_range": null`). *(My call: Nick asked for a per-thumbnail range reflecting that thumbnail's typical confidence without typing numbers.)*
- The first reference of the class `turtle` is active when a session opens. *(My call.)*
- Session seeds show in the strip after the references of their label, as in v1.

### Groups (builder, deepthinker)

- `symsorter review-build` gains `--group`: georeference each candidate's box centre (projection height corrected per flight as in the direct-georeferencing skill; LAKE: GNSS→AHD, +~7 m) and link candidates photo to photo within each flight line with a one-to-one assignment (gate 4 m, max gap 1 photo), exactly as `group_sightings.py`. Two candidates from one photo are never linked.
- Each item gets `group` (group id, `<flight line>#<n>`), and the header records the method and settings. Without pose for a frame, its candidates are singleton groups, and the summary says how many.
- `candidates_version` changes when grouping changes, so a started log refuses a regrouped file (as v1).

### The queue and the engine

- The unit of the queue is a **group**. A group's **shown sighting** is its highest-scoring member still undecided; its score and embedding are that sighting's.
- Ranking for the next screen, with the active reference R (label L, range [lo, hi] or none):
  - eligible = groups still in the queue whose shown score is inside R's range (all groups if R has none);
  - `sim` = max cosine of the shown sighting to {R} ∪ seeds(L);
  - `rank = w · score_pct + (1 − w) · sim_pct` over the eligible groups, `w` = the active library's `score_weight` (default 0.8, v1 formula; Nick: "always sorted by confidence and then by DINO, but we limit the confidence"), `score_pct` fixed over all candidates, `sim_pct` over the eligible groups. The weight in use is logged per screen (`blend`). waves/v2 drops v1's `score_weight 0`: its range now does that job. *(My call.)*
  - the screen is the top `cols × rows` eligible groups.
- If no group is eligible for R, the window says so and asks the reviewer to click another reference; the queue isn't empty until every group is decided.
- Changing the active reference re-ranks the **next** screen; the screen on view never changes under the reviewer. *(My call.)*
- On commit, per tile: stamped → the group gets the label (shown sighting: seen; others: carried); unstamped → the whole group rejected; "this sighting only" → that sighting rejected, the group stays with its next-best sighting; unsure (U) → shown sighting unsure, rest of the group carried unsure. *(My call for unsure: an unsure animal stays unsure as a whole.)*
- Seeds: for each label stamped on the screen, the stamped tile least similar to that label's current target set joins seeds(L). Unsure tiles never become seeds (v1).
- Undo (Z) takes back the whole last screen, including carried labels, single-sighting rejects and seeds.

### Decision log v2

`<flight>/decisions.jsonl`, schema `symsorter.review_decisions/2`, one row per committed screen:

`{schema, flight, candidates_version, golden_versions {class: version}, blend, grid, reviewer, time, screen, key ("Enter" | "Z"), active_ref (reference id), active_range ([lo, hi] | null), shown [shown sighting ids], labels {id: label} (stamped shown sightings), unsure [ids], single_rejects [ids], carried {id: label | "unsure" | "rejected"} (every unseen sighting a screen decided, including the rest of a rejected group, so the row stands alone for marine_objects), seeds_added {label: id}, zoom, undo (N | absent)}`

Rejected = shown − labelled − unsure − single_rejects (each rejects its whole group). The log is the only state and replays as a stack, as v1. `summary.json` sits beside it.

### Summary

Per flight: screens, tiles shown, groups decided, sightings decided (shown and carried), by label; **turtle groups per flight line and in total**, with the between-line range; groups with a single-sighting reject; singleton groups without pose; time per screen. No coordinates.

### The window

- Stamp: blue veil plus the label in large white capitals, centred; hidden under the pointer. A stamped tile clicked again with the same active label is unstamped; with a different active label it is restamped. *(My call.)*
- Strip: references grouped by class, label under each, the active one outlined.
- Exploded view: a popup over the grid, sightings in photo order at the grid's tile size (wrapping if many), each clickable to toggle ✕; a tile whose group has a ✕ shows a small ✕ badge.
- Help line lists: click stamp · Shift-click range · right-click group · U unsure · Delete clear · Enter commit · Z undo · Space boxes · hover/wheel zoom.

## Validation

- Engine tests: group queue view-once; stamp, reject-group, single-sighting reject, unsure and carried rules; same-photo rule in grouping; range filtering; seeds per label; undo of carried labels; replay gives the same next screen; v1 log refused with a clear message.
- Builder test: synthetic flight line with known animals and a rock in the same photo as a turtle → two groups.
- LAKE dry run on deepthinker: group run C candidates, replay the reviewed human marks as a perfect reviewer, report screens to 50/80/95% of animals against v1 (12/40/123) and the turtle group count against the georeferenced count of the same marks.
- Nick's GUI check on the laptop.

## Left to the builder

- Module split, widget layout and styling, stamp font sizing.
- How `review-build --group` reads pose for LAKE (location.csv) and DJI XMP otherwise; reuse the direct-georeferencing skill's code.
- Range "auto" details beyond the rule above.

## Open (for Nick)

1. **Score floor and size gate** for the rebuilt LAKE candidates: grouping makes a higher floor safe for animals (0 of 93 multi-sighting turtles lost at 0.5); a size gate of about 12–62 px at 75 m (set in metres) drops ~970 candidates and no marked turtle.
