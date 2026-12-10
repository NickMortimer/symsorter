# Blind skill-review slices from sealed surveys (design)

Date 2026-12-05. Branch `feat/blind-slices`, **rebased on `feat/review-session`** (it needs
`symsorter/review/{pose,grouping,golden}.py`, which exist only there; this branch merges after that one).
Owner: Nick. Agent name `symsorter/blind-slices`.

## Intent

Measure, honestly, how good the turtle detector is across flights, and how many turtles human review
misses. "Honest" means the numbers do not depend on what the model or the original reviewer chose to look at.

The design uses:
- **The sealed surveys** (`~/proj/slices/sealed_surveys.txt`, 62 surveys, `manual=yes` in marine_objects
  `config/surveys.csv`). No model is ever trained on them.
- **A probability sample of ground cells.** Every cell's chance of being drawn is known, so the estimates
  are design-unbiased whatever the predictor's quality.
- **Blind human search.** Four reviewers check about 600 slices each, and about 25% of slices are checked
  by two of them. This is a double-observer design.

The comparison has three observers: the detector, Oceane's original per-frame marks, and the blind reviewers.

This is the **skill review**. It is separate from the **count review**, the per-flight gold count done in
rounds. That is already in the review window and is not part of this design.

## Goals

1. A CLI, `symsorter blind-slices`, that turns sealed surveys into a blind slice set with:
   - known inclusion probabilities,
   - an order reviewers can stop anywhere in,
   - a double-review assignment for 4 reviewers.

   Nick runs it himself on the sealed surveys. It is developed and tested on LAKE (unsealed) and on
   synthetic data.
2. Slice images named by random UUIDs, carrying nothing that leads back to a survey, frame or place
   (no EXIF, no file names, no coordinates).
3. A key that maps each UUID to its survey, frame and window, **encrypted to Nick's gpg public key**. It is
   the audit trail, and it can only be read once Nick decides to unseal.
4. A dot mode in the slice review window: one click per animal, with a fixed class list and an explicit
   "searched, done" per slice.
5. Later, in a separate plan, an analysis that joins reviews and the key to give these estimates with
   confidence intervals:
   - model recall and precision,
   - Oceane's miss rate,
   - each reviewer's miss rate,
   - turtles missed by every observer.

## Non-goals

- Finding new kinds of things. The class list is fixed. Boats, people, beach and land are out of scope.
- Training on anything in the sealed surveys. Blind reviews and the key are never inputs to training.
- GRAV, and any survey on the exclude list. The estimates do not cover mating aggregations.
- Per-survey precision. Estimates are pooled across surveys, which is what "skill across flights" needs.

## Anti-goals (failure even if it runs)

- A slice, its file, or any file a reviewer receives that reveals its survey, place or time.
- A reviewer who sees model boxes, Oceane's marks, the stratum or the predictor score while searching.
- Inclusion probabilities that are unknown, zero for some eligible cell, or recomputed differently at
  analysis time.
- Any coordinate, survey name or image from a sealed survey passing through an agent's context. The CLI
  prints counts only.

## Constraints

- The agent never opens sealed survey folders. Only Nick runs the CLI on sealed surveys.
- Encryption uses the system `gpg` (`gpg --encrypt --recipient <Nick's key id>`). There is no Python
  crypto dependency (`cryptography` is not installed; `age` is not available).
- Frames are on `/mnt/raid/fielddata1/Nick/turtle_stuff/surveys/<country>/<site>/<flight>/`. The laptop
  may use other roots: the same `--survey-root` (repeatable) as `review-build`.
- Oceane's marks are labelme JSONs next to the frames, as on LAKE: point shapes `turtle_deep`,
  `turtle_surface`, and others such as `human` and `ray`. This is assumed for the sealed surveys too, and
  the CLI reports per survey how many frames had a labelme file.
- **Frame pose: the CLI builds it from EXIF/XMP** (GPS, `RelativeAltitude`, gimbal yaw) into the pose CSV
  that `symsorter/review/pose.py` reads, as `~/proj/review/build_v2/lake_pose.py` did for LAKE.
  - **Intrinsics** come from the frame's DJI lens calibration (XMP `DewarpData`: fx, fy, centre offsets,
    k1, k2, k3) when present; LAKE's P4 RTK has k1 ≈ −0.26, which moves edge pixels by metres, so it must not
    be ignored (found by the Task 1 LAKE check, 2026-12-05). Without it, the camera is nominal from the EXIF
    focal length and a sensor-size table, with no distortion, and the report counts such frames.
  - **Height offset** (*Claude's call*): h = RelativeAltitude + a per-flight offset that the CLI **fits
    itself**. It picks the offset (searched −5…+15 m in 0.5 m steps) that minimises the ground spread of
    Oceane's repeat marks of the same turtle across overlapping frames. That is the check that confirmed
    +7 m on LAKE. A flight with fewer than 10 repeat-mark pairs uses the median offset of the other
    flights.
  - **Overrides.** `--height-offsets FILE` can override the fit per flight. The fitted offsets and the
    spread before and after go in the key, and the counts in the report.
- The detector for the predictor is trained on unsealed surveys only. Nick runs it over every frame of
  each sealed survey (`predict_fast.py`, the same output as `lake_dets.jsonl`).

## Approaches considered

1. **Ground cells plus sequential Poisson order (chosen).** The sampling unit is a cell on the ground, so
   overlapping frames never enter the probabilities. Each drawn cell is shown through its most-nadir
   look. Sequential Poisson sampling (Ohlsson 1998) gives every prefix of the order an unequal-probability
   sample of that size, so reviewers can stop anywhere. It is simple to implement and test.
2. **Frame windows with an overlap gate.** This tiles frames and drops windows whose ground centre is
   already covered. Inclusion probabilities then depend on the gate's ordering and on pose errors, so
   they are harder to state exactly. Rejected.
3. **GRTS ordering (Stevens & Olsen 2004).** This is spatially balanced, and any consecutive run of the
   order is itself a balanced sample, so it is better spread than approach 1. It is more complex (a
   hierarchical quadtree addressing scheme), and the reference implementation is R `spsurvey`. Left as
   v2 if pooled estimates prove too noisy. The local pivotal method (Grafström, Lundström & Schelin 2012)
   spreads well but has no stop-anywhere order, so it is not used.

## Design

### 1. Population: ground cells per survey

- **Footprints.** Project each frame's footprint to the ground: a flat sea surface at height 0 AHD, using
  the pose. The cell side is the ground size of 624 px at the survey's median ground sample distance.
  Lay a square grid in a local metric frame (UTM of the survey's centroid) over the union of footprints.
- **Coverage.** A cell is **covered** if at least one frame sees the cell's whole square with at least
  64 px to spare on every side, so the slice margin is real image.
- **Look.** The cell's **look** is the covering frame whose image position of the cell centre is closest
  to the image centre (most nadir). The slice is the 624 + 2·64 px window centred there, axis-aligned in
  image pixels. Ties go to the earliest frame.
- **Mark positions.** Each Oceane point mark is projected to the ground. A turtle marked in k overlapping
  frames gives k nearby ground points. They are clustered into one **animal** with single-linkage at half
  a cell side, within one flight, as the review's grouping does. The animal's position is the cluster
  median, and it belongs to the cell containing that position. The CLI reports how many animals' points
  span more than one cell, as a pose-error check.
- **Exclusions,** each counted per survey in the report and the key:
  - surveys on `--exclude` (default list: every `*/GRAV/*` survey);
  - cells not covered;
  - cells whose look is judged land, beach or boat.

  The land/beach/boat judgement is DINO kNN (k = 5) of the look's centre crop against the golden library's
  reject kinds. The `reason` field of reject v2 says the kind; land/beach/boat means `beach` or `boat`.
  This is set against the animal and ocean/benthic/waves items. A cell is excluded if the majority of the
  5 neighbours are beach or boat.
  - **The reference set exists:** `golden/reject/v2` and `v1` under the review golden root (deepthinker
    `~/proj/review/golden`). Every item's manifest `reason` starts with its kind (`waves:`, `benthic:`,
    `ocean:`, `beach:`, `boat:`), and its embedding is in that version's `embeddings.npz`. The animal items
    are the other golden classes. Nick sorted all of these boxes himself, from unsealed surveys only.
  - **Embeddings** of the looks use the same DINO encoder (`dinov3:dinov2-base`, tight + context crop as
    `symsorter/review/crops.py`). The CLI checks that the encoder names match. **Cells with an Oceane turtle are never excluded.**

### 2. Strata and predictor

- **Strata,** per survey:
  - **M:** cells holding at least one Oceane turtle animal.
  - **N:** cells sharing an edge or corner with an M cell.
  - **R:** all other covered, non-excluded cells.
- **Predictor score:** the maximum detector score of any detection whose box centre falls inside the
  cell's slice window on its look. The score is 0 if there is none. Every cell gets one, M included.

### 3. Inclusion probabilities and order

- **Budget.** The budget is B unique slices in total (`--budget`, default 1,900), split by stratum shares
  `--shares M,N,R` (default 0.25, 0.25, 0.50). If M has fewer cells than its share, all M cells are taken
  (π = 1) and the remainder goes to N and R in proportion.
- **Allocation across surveys.** Within a stratum, the budget is spread over surveys in proportion to
  each survey's count of cells in that stratum.
- **Selection weights.** Within (survey, stratum) with n target and cell weights w_i, use
  w_i = (1 − λ)·(s_i + ε)/Σ(s + ε) + λ/N_h, where:
  - s_i is the predictor score,
  - ε = 0.01 is the floor that keeps every π > 0,
  - λ = 0.3 is the defensive uniform share (Hesterberg 1995),
  - N_h is the cell count.

  For M cells, use s_i = 1 (take-all or uniform).
- **Probabilities.** π_i = min(1, n·w_i), repeated so that capped cells hand their excess on (standard πps).
- **Order** (*Claude's call*). The sequential Poisson list is per stratum, across all surveys: the
  stratum's weights w_i are formed over all its cells, with the survey allocation built in as above.
  Draw u_i ~ U(0, 1) from `os.urandom`, take ξ_i = u_i/w_i, and sort ascending. A prefix of a stratum's
  list is then that stratum's sequential Poisson sample of that size, whichever surveys it falls in.
- **Global order.** The strata are interleaved deterministically, using the shares after reallocation
  (so a take-all M is placed evenly). Position k goes to the stratum whose count so far is furthest below
  share × k, with ties broken in the order M, N, R. The rule and the realised shares are stored.
  - The analysis treats the first n' of a (survey, stratum) list as a sequential Poisson sample of size n'
    with π_i(n') = min(1, n'·w_i), recomputed with the same capping.
  - The w_i and the cap rule are stored (encrypted) so the analysis recomputes exactly the same thing.

### 4. Reviewers and double review

- **Reviewers.** There are four, given by `--reviewers a,b,c,d`. Each reviewer gets a review with a fresh
  UUID, minted by the CLI, and its own slice project.
- **Double review.** 25% of unique slices (`--double 0.25`) are chosen by taking every 4th slice of the
  global order, so the doubles are spread through it. Each is assigned to one of the 6 reviewer pairs in
  turn (about 80 per pair at the default budget).
- **Singles** are dealt round-robin.
- **Order per reviewer.** Each reviewer's list follows the global order, so stopping early keeps their
  part a valid prefix. Reviewers are never told which slices are doubles.

### 5. Files

```
<set>/
  reviewer-<review uuid>/            # one per reviewer; this folder is all a reviewer receives
    project.json                     # new schema symsorter.dot_project/1 (not marine_count.slice_project,
                                     #   which marine_objects owns): review uuid, reviewer, slice list in
                                     #   order (slice uuid, image), slice 624 + margin 64, class list
    images/<slice uuid>.jpg          # 752x752 crop, quality 92, no EXIF/XMP/ICC
  set.json, README.md               # set card and description (provenance; no survey names)
  slices.csv                         # slice uuid, review uuids, stratum, survey index (1..S, not the name),
                                     #   order, pi, w, oceane_turtles (count in the cell), predictor_score
  key.jsonl.gpg                      # encrypted: per slice uuid -> survey id, frame, window x0/y0, cell id,
                                     #   look's pixel position of the cell centre, Oceane mark ids in the cell;
                                     #   per survey: cell counts by stratum and exclusion, pose source,
                                     #   GNSS->AHD offset; run: git commit, CLI args, budget, shares, λ, ε,
                                     #   cap rule, the u_i draws; per animal: its marks and cells
  report.json                        # counts only: surveys used/excluded, cells by stratum and exclusion,
                                     #   marks split across cells, frames without labelme, frames without pose
```

- `slices.csv` holds only the numbers selection and analysis need, as Nick asked. Its survey index lets
  the analysis bootstrap by survey without naming one.
- **Provenance (Nick 2026-12-05).** Every output says which models made it, and the weights are kept:
  - **Frozen models.** The detector and the slice model (if used) are copied once to
    `~/proj/models/frozen/<name>-<sha12>/` (read-only) with `weights.pt` and a `model.json` card: name,
    sha256, training run folder, training list files with their sha256, the LAKE scores that chose it, date.
    Frozen weights are never deleted. Weights stay out of git; the card is what gets cited.
  - **Detection manifest.** The sealed-scoring wrapper writes `<dets-dir>/manifest.json`: model card sha256 and
    weights sha256, threshold, tiling, predictor script and its git commit, date, and per flight the frame
    and line counts. `blind-slices` refuses a dets dir without it, or one whose weights sha256 does not match
    `--predictor-card`.
  - **Set card.** Each set gets `set.json` (unencrypted, no survey names): set uuid, created time, symsorter
    git commit, CLI version, the predictor's model card (name + sha256), golden reject versions and the
    encoder name, budget, shares, λ, ε, double share, reviewer review uuids, and the sha256 of `slices.csv`
    and `key.jsonl.gpg`. Plus a short `README.md` saying what the set is, how it was drawn, and the rules
    (never train on it; one scoring per final model). `report.json` and the key carry the same set uuid.
  - **Reviews and scores name their inputs.** Each `symsorter.dot_review/1` row carries the set uuid. A
    benchmark score (stage 9) records the set uuid, the scored model's card sha256, and the threshold; every
    scoring is appended to `<set>/benchmark_uses.jsonl` so "once per final model" can be checked.
- Slice UUIDs and review UUIDs are `uuid4` from `os.urandom`. Nothing is derived from a seed that could
  be recomputed.
- The CLI writes `key.jsonl` only through a `gpg --encrypt --recipient` pipe. The plaintext never touches
  disk. It refuses to run without `--gpg-recipient`, and checks the key exists before doing any work.

### 6. Dot mode in the slice review window

- **Showing the slice.** A `symsorter.dot_project/1` project opens the dot viewer: no outline tools, no SAM, no
  drafts, nothing drawn but the reviewer's own dots, and no stratum or score shown anywhere.
- **Keys.** 1 turtle surface, 2 turtle deep, 3 dugong, 4 ray, 5 shark, 6 other animal, U can't tell. The
  number sets the class for the next click, and a click drops a dot at the animal's centre.
- **Editing.** Clicking a dot removes it, and Z undoes.
- **Finishing.** `D` (done) saves the slice as searched, with or without dots, and goes to the next.
  There is no skip. Closing the window resumes at the first slice not done.
- **Rows.** Each row in `review.jsonl` (new schema `symsorter.dot_review/1`) has: slice uuid, review uuid,
  reviewer, time, dots [{x, y, class}] in slice pixels, and seconds on the slice.
- **Sync.** Laptop sync is the same as for slice projects.

### 7a. Adjudication (Nick 2026-12-05; built with the analysis)

Blind review alone would count real turtles that every human missed as model false alarms. After the blind
review, an **adjudicator** judges each disputed point:
- detections of the scored model (at its threshold) that no reviewer dotted;
- dots made by only one reviewer of a double-reviewed slice;
- single-reviewed dots the scored model did not find;
- **controls:** about 10% extra points that both reviewers agreed on, to measure the adjudicator's own
  consistency.

How it is shown (*Claude's call*, agreed by Nick):
- the whole 752 px slice, a ring on the one point being judged, zoom allowed;
- no boxes, no other dots, no scores, and **not who made the point** (model or reviewer);
- points shuffled across slices.

Answers: turtle surface, turtle deep, other animal (class), not an animal, can't tell. "Can't tell" is
reported both ways (as turtle and as not). **Nick adjudicates** (2026-12-05): he is the most experienced
eye, and he is not blind anyway (he runs the slicer, holds the key and chose the model), so he is not one of
the four reviewers. The four blind reviewers then adjudicate a random ~100 of the same points between them
(about 25 each), **only after their own blind list is complete and synced** (the tool checks), and **never
points from slices they reviewed**; agreement with Nick (per class, deep and surface separately) is reported as the reference's own
uncertainty. Having seen model detections, they are not fully blind for any later extension of the set;
prefer fresh reviewers for extra rounds, or report it. Rows go to `adjudication.jsonl` (schema
`symsorter.adjudication/1`) with set uuid, point id, answer and time. The adjudicated truth becomes the
reference for precision, and the model joins the reviewers as an observer in the capture–recapture.

### 7. Analysis (separate plan; recorded here so the design is complete)

- **Matching.**
  - A model detection "finds" a dot if its box, grown by 8 px, contains it (the LAKE rule). Detections are
    on the look's frame, mapped into the slice.
  - Oceane marks are mapped into the slice from the key.
  - Two reviewers' dots match within 0.5 × the median turtle length in pixels (from LAKE: about 25 px).
- **Estimators.**
  - Horvitz–Thompson totals with π from §3.
  - Model recall = HT(turtles found by the model) / HT(all turtles found by anyone).
  - Precision from detections in sampled cells.
  - The double-reviewed subset gives each reviewer's detection probability and the turtles missed by both,
    via Chapman's estimator. This is computed separately for deep and surface, to limit the bias from
    turtles that everyone finds hard to see (heterogeneity).
  - Oceane is compared as a third observer.
- **Uncertainty.** Bootstrap by survey (resample survey indices), 2,000 replicates.
- **Report.** Recall and precision at detector thresholds 0.3/0.5/0.7, Oceane's miss rate, reviewer miss
  rates, and the estimated turtles missed by all, each with a 95% interval, plus the effort table actually
  achieved.

### 8. Effort (4 reviewers × 600)

- **Slice counts.** 2,400 slice reviews = about 1,920 unique slices, about 480 of them double-reviewed.
- **Time.** Nick's own slice-review pace was 12–37 s per slice (mean, breaks removed) when checking drawn
  outlines. A blind dot search is assumed at 20–30 s, so 600 slices is 3½–5 h per reviewer. Sessions of
  about 150 are recommended.
- **Precision expected** (pooled, design effect 1.5):
  - model recall about ±5%, if about 450 turtle cells are reviewed;
  - Oceane's miss rate about ±2–3%;
  - 950 R cells bound "missed by everyone in open water" below about 0.3% of cells if none are found.

  The CLI prints this table for the chosen budget.

### 9. Known limits

- **Turtles move between frames.** One look per cell at one instant. A turtle can swim from an unseen
  cell into a seen one, or the reverse. This adds variance but no direction of bias. It is stated, not
  corrected.
- **Pose errors** split one animal across cells. This is reported, and the clustering is tunable.
- **Heterogeneity** (deep turtles hard for all) biases the double-observer estimate low. The deep/surface
  split reduces this but does not remove it.
- **Excluded cells.** Land/beach/boat cells are excluded by an image model. A turtle in such a cell is
  outside the estimate unless Oceane marked it.

## Contract and coordination

- New files and schemas: `symsorter.blind_slices/1` (`slices.csv` header comment, `report.json`),
  `symsorter.dot_project/1`, `symsorter.dot_review/1`, `symsorter.blind_set/1` (`set.json`),
  `symsorter.dets_manifest/1` and `symsorter.model_card/1`. Post a board NOTE before pushing: marine_objects may want to read dot reviews
  later.
- No change to existing slice projects or review logs.

## References (checked 2026-12-05)

- Ohlsson, E. (1998) Sequential Poisson sampling. *J. Official Statistics* 14(2):149–162.
- Stevens, D.L. & Olsen, A.R. (2004) Spatially balanced sampling of natural resources. *JASA* 99(465):262–278.
- Grafström, A., Lundström, N.L.P. & Schelin, L. (2012) Spatially balanced sampling through the pivotal
  method. *Biometrics* 68(2):514–520.
- Marsh, H. & Sinclair, D.F. (1989) Correcting for visibility bias in strip transect aerial surveys of
  aquatic fauna. *J. Wildl. Manage.* 53(4):1017–1024.
- Hesterberg, T. (1995) Weighted average importance sampling and defensive mixture distributions.
  *Technometrics* 37(2):185–194. (not re-checked)
- Chapman, D.G. (1951) Some properties of the hypergeometric distribution with applications to zoological
  sample censuses. *Univ. Calif. Publ. Stat.* 1:131–160. (not re-checked)

## Left to the builder

- The module layout under `symsorter/blind/`.
- How the footprint projection reuses `symsorter/review/pose.py` versus the LAKE pose script.
- The exact πps capping loop.
- The dot-mode widget details within the slice review window.
- The tests, which use a synthetic survey: a frame grid with known pose, planted marks and detections, so
  that inclusion probabilities, exclusions, ordering and no-leak properties are checked exactly.
