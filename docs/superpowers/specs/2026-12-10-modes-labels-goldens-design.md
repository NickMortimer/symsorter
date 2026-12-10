# SymSorter modes: one label store, scores and sightings everywhere, goldens in the app (design)

**Date:** 2026-12-10
**Status:** for Nick's approval
**Base:** `main` @ e7179cc (`feat/blind-slices` and `feat/lake-human-coco` merged 10 December: review window,
dot viewer, adjudication, app builds). Work goes on `feat/modes`.
**Sources:** the 9–10 December conversation with Nick; the `/code-review` of SymSorter run on 9 December (keys,
zoom and pan); the turtle depth review (`~/proj/depth/turtle_depth_r01`).

## Why

SymSorter grew one screen at a time, and each screen does part of the job:

- **The grid** (the original screen) is the only place to see *everything with one label together* and to pick a
  working method freely: key one thumb, select a run, sort by similarity and sweep, group by class. But it ignores
  detector confidence, does not collapse repeat looks of one animal, cannot create or edit a class, and
  "untouched" is ambiguous (agreed, or never seen?).
- **The review window** (`feat/review-session`) guarantees each candidate is seen once, logs how each was
  decided, groups repeat looks of one animal by ground position (`symsorter/review/grouping.py`), shows a golden
  reference, and ranks by detector score. But it only opens a flight built by the command line, and goldens are
  built by two CLI steps (`review-golden-shortlist`, `review-golden-finalise`).
- **Dropcam** has no detector and scores frames by sharpness.
- Zoom, pan and single-letter keys differ from screen to screen (code review, 9 December).

Nick's framing (10 December): the grid is the **audit** screen that lets users pick their method; the review
window is **drone mode**; detector confidence now travels with every thumb except in dropcam, so tools should use
it; goldens may come from the set that is open.

## Modes (what each screen is for)

| Mode | Screen | For | Input |
|---|---|---|---|
| **Audit / explore** | the grid | any set of images; free method; checking labels class by class | a folder + embeddings |
| **Drone review** | the review window | drone detections: view once, sightings collapsed, goldens, scores | a flight folder |
| **Dropcam** | dropcam window | best frame per burst per station | station folders |
| Slices, dots, adjudication | as now | unchanged | as now |

The grid and drone review are two ways of labelling the **same** items: a flight can be labelled in drone review
and audited in the grid, and the audit's fixes are part of the flight's record.

## Goals

### 1. Shared labels, keys and scores (the foundation)

1. **One thumb record.** Every item a screen shows can carry, beside its image and embedding: `score` (detector
   confidence, or dropcam sharpness), optional `probs` (a model's class probabilities, e.g. surface vs deep),
   `flight`, `frame_stem`, `box`, `group` (sighting id) and `survey`. All optional; a plain folder of images has
   none and works as today.
   - Read from, in order: the flight's `candidates.json` (drone review), a sidecar `items.json` beside the
     embeddings, else nothing.
   - **`items.json` is new and defined here** (`symsorter.items/1`): `{"schema", "encoder", "items": [{"file",
     "id", "survey", "flight", "frame_stem", "box", "score", "probs", "group"}]}`, keyed by `file` (the thumb's
     file name in the folder). `score` is the detector confidence in [0, 1] (dropcam: sharpness, flagged by
     `"score_kind": "sharpness"`). A NOTE goes on the board before marine_objects writes it. *(My call: nothing
     writes one today.)*
2. **One label store per set.**
   - **Drone flight:** `decisions.jsonl` (`symsorter.review_decisions/2`) stays the review engine's record,
     **unchanged**. Grid edits on a flight go to a separate append-only **`<flight>/audit.jsonl`**
     (`symsorter.audit/1`: one row per change: `id` (candidate id), `label` (a class name, `reject`, or `null` to
     clear), `reviewer`, `time`, `how: "grid"`). The review engine never reads it, so resume and replay are
     untouched. *(My call, replacing the earlier "append to decisions.jsonl": that file's rows are whole screens
     the engine replays.)*
     - **Current label** of an item = its latest `audit.jsonl` row if any, else its decision from the log, else
       none.
     - An audit row on an item drone review has not shown yet is allowed; drone review still shows it (view-once
       is about the review pass), and the grid shows it as "labelled in audit, not yet reviewed".
     - One screen at a time per flight: opening a flight in the grid while its review window is open (or the
       reverse) is refused, by the same lock file in the flight folder.
   - **Grid on a flight:** the flight has no thumb images (drone review crops from frames at run time). A new
     command, `symsorter review-export-thumbs <flight>`, writes `<flight>/thumbs/<candidate id>.jpg` (the context
     crop), `<flight>/thumbs/items.json`, and a grid npz with the combined tight+context embedding the review
     already uses, keyed by those file names. The grid opens that folder; file name = candidate id, so audit rows
     land on the right ids. *(My call.)*
   - **Plain folder:** `classifications.json` as now, plus the reviewer (from `review.json` or the app's reviewer
     setting) and a per-item save time, so read-back no longer depends on folder naming.
   - The grid shows **seen vs unseen** in a set that has a decision log, so "untouched" is no longer ambiguous.
3. **Number keys are classes everywhere.** `1`–`9` are the classes in `classes.yaml` order on every screen that
   labels (grid, drone review brushes, dot viewer). Single letters are reserved for tools and navigation, from one
   shared keymap module (`symsorter/keymap.py`) that every screen reads; its HELP text is generated from it.
4. **Class editor** (Classes menu, all screens): add, rename, remove, reorder classes; key, colour and
   description (the labelling rule) per class. Saves `classes.yaml`.
   - Keys are checked against the keymap and each other; a clash is refused with the clashing action named. Qt's
     `activatedAmbiguously` is connected to a status-bar message as a backstop.
   - **Classes are identified by name** in every store (decision logs, audit logs, golden folders). A rename adds
     an `aliases: [old name]` entry to the class in `classes.yaml`; every reader maps an alias to the current
     name, so logs and goldens are never rewritten. Removing a class in use asks: move its items to another class
     (written as audit rows), or clear them. *(My call.)*
   - **Which `classes.yaml`:** the grid uses the set's own (as now). Drone review uses `golden/classes.yaml` at the
     golden root (new; created from the golden folders when missing), so its brushes and numbers come from the
     same file the editor saves. A golden folder with no class entry is shown at the end with no number; a class
     with no golden has a number but no reference. *(My call.)*

### 2. Scores and sightings in the grid

1. **Score:** sort by score (high or low first), filter to a score range, and show the score on each thumb when
   labels are shown (`L`). With `probs`, sort by one class's probability. Auditing a class by score finds doubtful
   labels quickly (a "surface" thumb the depth model gives 0.1).
2. **Sightings:** when items carry `group`, a toggle collapses each sighting to one tile (the highest-score look,
   with the `×N` badge the review window uses). A label applied to a collapsed tile applies to every look in the
   sighting; expanding shows the looks again. Grouping is computed by the existing `review/grouping.py` when the
   flight has poses, or read from `group`.

### 3. Goldens from the open set

1. **Propose:** with a set open in the grid, "Propose goldens for class X" runs the existing proposal (k-means on
   the embeddings; the most typical member of each cluster; coverage picks per view, site and small boxes) on the
   open set, restricted to items labelled X if any are.
   - **With scores**, each cluster gives its typical member from the **confident** end, and the proposal adds a
     few from the **uncertain** band (`probs` or `score` near the class boundary) as **boundary references**.
     Without scores it falls back to similarity alone, as now.
2. **Pick** in the grid (the proposals are shown sorted and marked), then **Save as golden** writes
   `golden/<class>/v<N>/` (manifest, thumbs, embeddings) exactly as `review-golden-finalise` does now. Earlier
   versions stay, so sessions already started on them stay valid. Each item records its thumb id, survey and
   whether it is typical or boundary.
   - **Embeddings for the golden** are made at save time from the picked thumbs with the golden root's encoder
     (DINOv3, as the review uses): the context embedding from the whole thumb, the tight one from the thumb
     cropped to the item's `box` when `items.json` gives it, else a centre crop of the review's tight size. So a
     golden can be saved from any folder, and always matches the flights' encoder; `check_encoders` keeps
     guarding it. *(My call; slower than copying, but a few dozen thumbs on the CPU is seconds.)*
   - The same applies in Part 4: a thumb folder opened as a flight is encoded into tight+context pairs on first
     open (cached beside it).
3. **Seal check on save:** an item from a sealed, dropped or locked survey (`~/proj/slices/sealed_surveys.txt`,
   `dropped_surveys.txt`, `split.json["locked"]`, matched on the last path part) is refused, whatever the open
   set holds. Per-library exclusions (LAKE, GRAV) are an option in the save dialog.
4. The two CLI commands stay and call the same functions.

### 4. Drone review for any thumb folder (the depth review)

1. **Open a thumb folder as a flight:** the review window accepts a folder with images, embeddings and an
   `items.json`, building its candidate list in memory (no `candidates.json` needed). Groups come from `group`
   if present.
2. **Target outline** on each tile, toggled with `Shift+O` as in the grid, read from the LabelMe file beside the
   thumb.
3. **Fixed order** sort option (`fixed`): a seeded shuffle, the same for every reviewer, for blind passes where a
   similarity or score order could steer labels. Recorded in each row's `sort`.
4. **Pre-applied labels are not built here:** a check pass (correcting earlier labels) is an **audit** and is done
   in the grid, which already shows earlier labels. Drone review is for labelling from scratch.

### 5. Zoom, pan and the data-loss fixes

1. **Fix first** (outline viewer, from the code review):
   - Backspace while drawing a lasso removes the last lasso point, not a polygon.
   - Ending a pan keeps a half-drawn lasso or box.
   - Esc, Close and the window's close button ask before discarding unsaved edits, as slice review does.
2. **One way to zoom and pan on every image screen**, from one shared view built on `OutlineCanvas`:
   - Ctrl+wheel or pinch zooms at the pointer, scaled by the wheel delta (a trackpad flick no longer jumps to the
     limit); a plain two-finger scroll pans.
   - Hold Space and left-drag pans (a tap of Space still does what it does on that screen); middle-drag pans;
     Alt+drag is dropped (Linux window managers take it).
   - `F` fits; `Ctrl+0` resets.
   - Used by the outline viewer, slice review, frame panel, dropcam's Z zoom and the classification viewer.
3. **Grid zoom:** Ctrl+wheel and the standard zoom keys (`QKeySequence.ZoomIn/ZoomOut`, `Ctrl+=`, `Ctrl++`,
   numpad) change thumbnail size; `Ctrl+0` resets. Crop zoom moves off `Shift+Ctrl+=` to a layout-safe key.
4. **Dropcam keys:** ignore keys with Ctrl/Alt/Meta held (so Ctrl+X no longer knocks out a frame); restore the
   top panel on focus loss; move station navigation to the shared keymap.

## Non-goals

- A database-wide golden search across every detection on the raid. Later, once the GPU is back and an index is
  worth building.
- Merging `classifications.json` and `decisions.jsonl` into one file format.
- Changing the drone review ranking, seeds, rejects or the decision-log schema beyond the `fixed` sort value.
  Grid edits live in `audit.jsonl`, not in the decision log.
- The app installers, sync buttons and reviewer IDs (done on `feat/blind-slices`); they pick these changes up.
- Moving the current depth round (`turtle_depth_r01`) off the grid.

## Constraints

- **Seal rules:** code, tests and fixtures never read sealed, dropped or locked survey data; tests use synthetic
  images, embeddings, poses and labels only. No survey photos, crops or coordinates in the repo.
- Existing files stay readable: old `classifications.json`, `decisions.jsonl` v2 rows without the new values,
  golden versions without the typical/boundary field.
- GUI behaviour is tested headless (`QT_QPA_PLATFORM=offscreen`) with synthetic key and mouse events, including
  the three data-loss cases and the shared zoom and pan.
- The keymap is the single source of key bindings; a test fails on any duplicate binding within a screen.

## Build order

1. Part 1 (record, label store, keymap, class editor), since everything else uses it.
2. Part 5.1 (data-loss fixes): small, urgent, independent.
3. Part 2 (scores and sightings in the grid).
4. Part 3 (goldens from the open set).
5. Part 4 (drone review for thumb folders).
6. Parts 5.2–5.4 (shared zoom and pan, grid zoom, dropcam keys).

Implementation: tasks run by `cursor-agent` (Grok models) as the implementer, each in its own worktree with a
synthetic-data brief and no paths to survey data, sandbox on; Claude reviews each task against this spec and owns
the merges. Nothing is pushed or merged into `main` without Nick.

## Left to the builder

- Widget layout of the class editor and the golden save dialog.
- How the grid marks proposed goldens and seen/unseen items, within the existing overlay style.
- The layout-safe key for crop zoom.

## Questions for Nick (1–2 decided)

1. **Letter keys in existing class files.** Numbers 1–9 become the classes, in file order, on every screen.
   Existing `classes.yaml` files may give a class a letter (`keystroke: p`), which can clash with tool keys.
   Proposed: a class's own `keystroke` stays as an **extra** key only if it is free in the keymap; a clashing one
   is ignored with a warning naming the clash, and the file still loads. Classes after the ninth are reached by
   their own key or the class menu. **Decided (Nick, 10 December): yes.**
2. **Seal check when an item's survey is unknown** (a plain folder, or no `survey` in `items.json`). Proposed:
   **refuse** to save it as a golden, with "survey unknown: add items.json with survey to use these as goldens".
   Safe, but blocks goldens from plain folders until they carry survey names. The sealed/dropped/locked lists
   stay at `~/proj/slices/` by default, as a setting, injectable for tests. **Decided (Nick, 10 December):
   refuse.**
3. **Reviewer in plain folders:** take it from `review.json` in the folder when present, else from the app's
   reviewer setting (as the review app does)? *(Proposed: yes.)*
4. **Collapsed sightings in the grid:** show the highest-score look *(proposed)*, or the sharpest?
5. **Number of boundary references** per golden proposal: *(proposed: 2 per class, beside about 8 typical.)*
