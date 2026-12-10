# Review session: view-once turtle review in SymSorter (design)

**Date:** 2026-12-04
**Status:** for Nick's approval
**Source brief:** [turtle-review-tool-brief.md](../plans/turtle-review-tool-brief.md) (Nick, 4 December). This design follows the brief except where the 4 December conversation changed it; those changes are marked *(changed)*.
**Evidence:** offline simulations on LAKE, deepthinker `~/proj/review_chase_test/` (`REPORT.md`, `alternate.py`, `blend.py`, results in `data/`).

## Why

Counts and training data both need flights where every candidate has been looked at by a person. Today review is partial: SymSorter grids sort by one seed image, reviewers scroll, and nothing proves every crop was seen. The aim is a review session where:

- every candidate thumbnail on a flight is shown to one reviewer **exactly once** and gets a decision;
- screens are ordered so the turtles come early and the blank tail is quick;
- the outcome is a fully labelled flight for one class: real ground truth for recall and precision, and verified positives plus hard negatives for training.

Run C on LAKE gives 6,916 detections at score ≥ 0.5 and 16,383 at ≥ 0.2 (2,316 frames), against the brief's ~3,000 per flight: about 340 screens of 48. So all-blank screens must cost one key press, and the order must front-load the turtles.

## Goals

1. A **Review session** window in SymSorter for one flight and one class (turtle first).
2. **Fixed screens, no scrolling** *(changed)*: a grid sized to the display. Every key press that ends a screen decides every tile on it, and every shown tile leaves the pool.
3. **Keys** *(changed: Nick, 4 December)*:
   - **T** with nothing selected: every tile on the screen is a turtle.
   - **R** with nothing selected: every tile on the screen is rejected.
   - Click tiles to select them, then **T**: selected tiles are turtles, the rest are rejected.
   - Select tiles, then **R**: selected tiles are rejected, the rest are turtles (my addition, for screens that are mostly turtles).
   - **U** toggles *unsure* on the selected tiles without ending the screen; unsure tiles keep that decision whichever key ends the screen. Unsure goes to an expert list, not yes/no.
   - **Z** undoes the last screen.
4. **Ordering** *(changed)*: rank = 80% detector score + 20% similarity to the seeds (see §Ranking). Seeds start as the golden set; after every screen with turtles on it, the **least similar** of those turtles joins the seeds (Nick's rule; the brief's farthest-point finding).
5. **Golden strip** *(changed: new)*: the preloaded golden thumbnails are always visible, with the session's seeds beside them.
6. **Golden library** built ahead of time from representative open surveys, versioned, and preloaded *(changed: Nick, 4 December)*.
7. **Every thumbnail is seen** *(changed: the cut-off slider was dropped)*. The session ends when the pool is empty.
8. An append-only **audit log** (the decision log) that is also the session's only state, so the session is **resumable** and the next screen after reopening is the same one.
9. A **per-flight summary**: tiles, turtles, rejects, unsure, screens, seeds used, and turtles found in the last 10% of screens (completeness check).

## Non-goals (this design)

- **The chase** *(changed: dropped for now, Nick, 4 December)*. It re-found a confirmed turtle's other looks quickly but did little for finding new animals, and every look is seen anyway. Candidates keep optional position fields so it can return without a format change.
- Several reviewers on one flight at the same time, shared pools, locking. One reviewer per flight at a time (Nick, 4 December).
- The brief's Phase 1 clutter pass and cross-class removal. The engine is class-agnostic so a later "clutter" pass can use it, but nothing here removes items from another class's pool.
- Alternating top/far screens. Simulated on LAKE and worse on every measure (§Evidence); not built.
- Second-reviewer sampling, conflict queue, kappa reporting. The decision log records reviewer and time so these can be added.
- Animal counts. They belong to marine_objects Plan 5 (unique-turtle count).
- Training export. marine_objects reads the decision log (contract below) in its own plan.
- Choosing or retraining the detector. Candidates come from whatever detections the builder is given.

## Anti-goals (would make it a failure even if it runs)

- Any tile leaving the pool unseen, or any path that decides a tile that wasn't on the screen being ended.
- Scrolling, or a screen bigger than the display, so a tile can be missed.
- Opening a sealed survey. The candidate builder refuses sealed surveys exactly like marine_count's `require_open`.
- Coordinates shown in the UI or written to summaries. Position fields, when present, live only in the candidate file.
- Detector scores shown on tiles: the reviewer judges the image, not the model.

## Constraints

- **Where things run.** Candidates, crops for embedding and embeddings are built on deepthinker (4090, can drop off the bus: build in resumable chunks). Review runs on Nick's laptop. Frames never cross the link: the laptop renders display crops from its own copies of the frames via `FrameResolver` and survey roots, as Slice review does.
- **Logic out of widgets.** A Qt-free engine (`symsorter/review/`) holds pool, ranking, seeds and decisions, tested with pytest. The window only draws the engine's current screen and sends selections and keys back. Qt tests run headless (`QT_QPA_PLATFORM=offscreen`).
- **Contract change.** The candidate file is written by the builder and read by SymSorter; the decision log is written by SymSorter and later read by marine_objects. Post a NOTE with both schemas on the board before building.
- **Encoder.** DINOv2-base through SymSorter's existing `dinov3` encoder type. Golden library and candidates must use the same encoder; both files record its name and the session refuses a mismatch.

## Approaches considered

| | Approach | Trade-off |
|---|---|---|
| **A (picked)** | New Review session window in SymSorter, with a Qt-free engine | Reuses encoding, frame lookup, thumbnail cache and keyboard handling; follows the Slice review pattern (contract + session + window); one reviewer per machine |
| B | Standalone local web app | Allows several reviewers and a shared pool, but rebuilds the grid, cache and encoding SymSorter already has; about twice the work for a need Nick doesn't have |
| C | Add view-once onto the existing grid | Cheapest, but a scrolling grid can't guarantee every tile was seen |

Nick picked A on 4 December.

## Evidence (LAKE simulations, 4 December)

Pool: run C detections ≥ 0.2 (16,383; 410 turtle looks matched to the reviewed human marks), perfect simulated reviewer, 48 tiles per screen, golden seeds = k-means centres of LAKE's own turtles (optimistic in absolute terms; the comparisons are what count).

- **DINO similarity alone is close to random on these candidates** (seed-similarity AUC 0.61): every candidate is already turtle-like to the detector. Similarity-only ordering reaches 80% of animals at screen 187; detector score at 41.
- **Blend** (`blend.py`), screens to reach 50 / 80 / 95% of animals: score only 8 / 41 / 123; **80/20 12 / 40 / 123, and 95% of looks at 180 vs 195**; 70/30 13 / 46 / 110; 50/50 26 / 70 / 149; similarity only 85 / 187 / 270. Nick chose 80/20.
- **Top/far alternation** (`alternate.py`): 3:1 to 1:1 all slower (95% of animals 155–209 vs 123) and the far screens held almost no turtles.
- **Chase** (`REPORT.md`): 94.5% of a turtle's other looks on the next screen at R = 10 m, W = 4 frames, but new animals found only 10–25 screens sooner. Deferred.

## Decided

### Files (one folder per flight and class)

```
~/proj/review/<flight>/                 (deepthinker; synced to the laptop)
  candidates.json          written by the builder (schema symsorter.review_candidates/1)
  embeddings.npz           ids + L2-normalised vectors (tight, context)
  <class>/decisions.jsonl  written by SymSorter (schema symsorter.review_decisions/1), append-only
  <class>/summary.json     written by SymSorter at session end
~/proj/review/golden/<class>/v<N>/      golden library (manifest.json, thumbs/*.jpg, embeddings.npz)
~/proj/review/golden/<class>/shortlist_v<N>/   shortlist for Nick to pick from
```

**candidates.json** (one per flight): schema, `candidates_version` (content hash), flight id, survey id, detector name and weights path, score floor, encoder name, and `items`: `{id, frame_stem, box [x1,y1,x2,y2] full-frame px, score, source ("detector" | extra label), line, frame_index, e, n}`. `line` (flight line), `frame_index` (frame number), `e`, `n` are optional and may be null: reserved for a later chase, unused here. The builder writes them as null until the chase exists. Items without a score (extras) rank with score 0.
Item ids are `<frame_stem>#<k>` (k = detection index in that frame after sorting by score descending, counted **before** the score floor is applied), so ids stay stable if the floor changes. Extra items are `<frame_stem>#x<k>` (k = index among that frame's extras).

**Candidates are frozen once a session starts.** The first decision row records `candidates_version`; the session refuses to open if candidates.json no longer matches. The builder refuses to overwrite candidates.json when any `<class>/decisions.jsonl` exists unless given `--new-version`, which moves candidates.json, embeddings.npz and every `<class>/` folder into `old_v<N>/` (next free N) and starts fresh sessions.

**decisions.jsonl**: one row per ended screen: `{schema, flight, class, candidates_version, golden_version, blend (score weight, 0.8), grid [cols, rows], reviewer, time, screen, key ("T" | "R"), shown [ids], positive [ids], unsure [ids], seed_added (id | null), zoom (null | 192 | 128 | 64)}`; rejects = shown − positive − unsure. Undo appends a row with the same header fields and `{"screen": N, "key": "Z", "shown": [], "positive": [], "unsure": [], "seed_added": null, "undo": N}`, where N is the screen taken back. Unreviewed = never shown. Replaying the log rebuilds the session, so the log is the only state: rows replay as a stack, each screen row pushes a screen and each undo row pops the newest surviving screen (and must name it). In a live session undo is one level: after **Z**, another **Z** does nothing until the next screen is ended. A row is written to the log before the session moves on, so a failed write never skips a screen number.

### The screen

```
 golden v1: [g1][g2][g3][g4][g5][g6]   seeds: [s1][s2][s3*]
 LAKE_20230502T1441 · turtle · screen 23 · pool left 5,912 · turtles 41
 ┌────┬────┬────┬────┬────┬────┬────┬────┐
 │    │ ▣  │    │    │    │    │    │    │
 │    │    │    │    │ ?  │    │    │    │
 │    │    │    │    │    │    │    │    │
 │    │    │    │    │    │    │    │    │
 └────┴────┴────┴────┴────┴────┴────┴────┘
 click = select · T = turtles · R = reject · U = unsure · Z = undo last screen · +/− = zoom
```

- Tiles show the **context crop** (244 px square centred on the box, scaled to tile size) with the box drawn.
- **Centre zoom** *(Nick, 4 December)*: the same crop levels as SymSorter's grid (none / 192 / 128 / 64 px of the context crop's centre, where the ROI is), stepped with **+ / −** (and SymSorter's Shift+Ctrl+= / Shift+Ctrl+−). Display only: it never changes ranking or decisions. The level applies to every tile, persists across screens and sessions, and is recorded in each decision row (`zoom`) so the log shows what the reviewer saw.
- Grid size (cols × rows) is chosen from the display so tiles are at least ~160 px; it follows the window size until the first screen is decided (so maximising before the first key takes effect), then it is fixed and stored in every decision row. On resume the stored grid is reused; tiles are scaled to fit the current display. If that would make tiles smaller than 120 px, the window says so and refuses to continue on this display, rather than changing the grid or scrolling (my call: keeps screen counts comparable and the next screen identical).
- The last screen of the pool may be short.
- **T** and **R** do nothing while any tile on the screen is still loading. A tile whose frame is missing or unreadable shows a grey "frame not found" / "frame unreadable" placeholder and can still be decided, so the session never blocks.
- **Z** undoes the last ended screen only: its tiles return to the pool and any seed it added is removed. Because ranking is deterministic, the same screen comes back.
- After the last screen the window shows the summary.

### Ranking

- Crops: tight (square, box's longer side + 25% margin, min 32 px) and context (244 px square). Both encoded; similarity uses the two embeddings concatenated and re-normalised (best in the LAKE test).
- `sim(item)` = max cosine to any seed. Seeds = the golden set for the class + session seeds.
- For each screen: `rank = 0.8 · score_pct + 0.2 · sim_pct`, where `score_pct` is the item's percentile of detector score among all candidates (fixed for the session) and `sim_pct` its percentile of `sim` among the items still in the pool (recomputed each screen). The screen is the top `cols × rows` by rank; ties keep candidate order. This is exactly what `blend.py` simulated.
- After a screen with any positives, the positive with the lowest `sim` (least similar to the current seeds) joins the session seeds. Unsure tiles never become seeds.
- The 0.8 weight is a session constant, recorded in each row, not a UI control.
- Golden negatives are not used in ranking in this version.

### Golden library

- **In scope for this plan**: a session can't start without a golden version.
- Built on deepthinker from the **train side** of `~/proj/slices/split.json` only, **excluding GRAV** (mating aggregation, very untypical: Nick, 4 December), so 6 surveys (MANGB ×5, NEDS ×1): never val (5), locked (2), sealed or dropped surveys, never LAKE. Source: confirmed turtle thumbnails (outline work, `thumb_roi.csv`).
- `symsorter review-golden-shortlist`: k-means on embeddings (k ≈ 12), most central item per cluster, plus a coverage check across surface/deep, sand/seagrass, glint, small/distant and main sites. Written as a SymSorter folder (`shortlist_v<N>/`: thumbs, encoding npz, classes.yaml with one class `golden`) so Nick picks the final 6–10 in the normal grid; his picks are that folder's `classifications.json`.
- `symsorter review-golden-finalise` reads the picks and writes `golden/<class>/v<N>/`: manifest (source frame, box, survey, encoder), small thumbnails (they ship with the library because there are only a handful and the laptop may not hold every source survey), embeddings.
- One shared set for all sites. Each decision row records the version. Changing the set means a new version, made between flights, never mid-session. A new flight opens with the newest version; a flight already started reopens with the version in its log's first row (the window says so if that folder is missing).

### Candidate builder

- `symsorter review-build` on deepthinker: flight id, detections file (start with the `lake_dets_*.jsonl` format), score floor (default 0.2, the floor of today's predictions), survey roots (`--survey-root`, repeatable). It refuses sealed surveys (flight or `--survey-id` on the sealed list). It finds each frame by stem in folders named for the flight only (`<root>/<flight>/images/`, `<root>/<flight>/`, `<root>/*/<site>/<flight>/`, or `<root>/` when the root is the flight folder), never by walking a survey root; an absolute frame path is used only if it exists in a folder named for the flight. Every frame must resolve before anything is archived or encoded, else it stops with the count and the first missing stems. It then cuts tight and context crops from frames, encodes both in resumable chunks, and writes candidates.json + embeddings.npz.
- Extra items (e.g. LAKE human marks missed by the model) can be added with `--extras` (JSONL of frame, box, source) and a `source` label. Default off: extras are for dry runs and separate sessions, never a measurement session, because they would inflate its recall. The summary splits counts by `source`.
- The builder lives in SymSorter for this version; it can move to marine_objects with Plan 3 (GPU tiling predictor).

### Sync

The same pattern as `scripts/slices-sync`, as a new `scripts/review-sync`: pull candidates*.json, embeddings*.npz, golden libraries and shortlists to the laptop; push decisions.jsonl, summary.json and shortlist classifications.json back. Each file has one writer.

### Summary at session end

Tiles shown, positives, unsure, rejects, screens, seeds used, positives found in the last 10% of screens, time per screen; counts split by item `source`. No coordinates.

## Validation

- Engine tests: view-once (no id shown twice; every id shown once by session end), each key with and without a selection, unsure handling, seed update, undo, replay gives the same next screen, candidates-version and encoder mismatch refusals, sealed refusal in the builder.
- A headless window test drives a tiny fake flight to the end with the keys.
- LAKE dry run on deepthinker: build LAKE candidates, replay the human marks as a perfect reviewer through the real engine with the same seeds as `blend.py`, and check screens to 50/80/95% of animals match its 80/20 row (12 / 40 / 123).
- Nick's GUI check: one real LAKE session (or part of one): screen size, keys, strip, undo, resume.

## Left to the builder

- Exact module split under `symsorter/review/`, widget layout and styling, how the strip handles many session seeds (scroll the strip only, never the grid).
- Grid sizing rule details.
- Crop caching on the laptop.

## Open

- Whether a clutter pass (brief's Phase 1) or the chase is wanted as a later plan.
