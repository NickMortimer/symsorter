# Adjudication tool (design)

Date 2026-12-06. Owner: Nick. Implements spec `2026-12-05-blind-skill-slices-design.md` §7a, with what the
LAKE dry run (Nick's 63 slices, 2026-12-05) taught. First use: the LAKE test set
`~/proj/slices/lake_dot_v2/` (test gpg key, unsealed). Later: each sealed set, built on Nick's laptop.

## Intent

Blind review counts real turtles that every reviewer missed as model false alarms, and charges reviewers for
turtles that were not visible in the frame they were shown. One person (Nick) judges every disputed point on the
slice image itself, without knowing who made it, and that judgement becomes the truth that recall, precision and
the Oceane comparison are scored against.

## What the LAKE run changed (Nick 2026-12-05/06)

- **Truth is judged on the slice image only.** 5 of the 13 turtles the marks put in Nick's slices were marked
  only on neighbouring frames and were not visible in the shown frame (model score 0 too). So Oceane's marks
  from other frames are *points to judge*, not truth. A turtle counts as present in a slice only if the
  adjudicator sees it there.
- **Oceane's (LAKE: the per-frame human) marks that no reviewer dotted are adjudicated too** (§7a listed only
  reviewer and model points).
- **Deep vs surface is unstable** (4 of 6 shared turtles classed differently). The analysis estimates recall on
  turtles pooled and reports deep/surface as a split; adjudication still records the class.

## Goals

- Build the list of points to judge from a set, its reviews, its key and the scored detections.
- An adjudication window: one point at a time on the whole slice, nothing that reveals the source.
- Export ~25-point subsets for the four reviewers' agreement check, never from their own slices.
- Write answers as `adjudication.jsonl` (`symsorter.adjudication/1`).

## Non-goals

- The analysis (Horvitz–Thompson, Chapman, bootstrap): a separate plan; it reads `adjudication.jsonl`.
- Running the model on slice images: detections on the look frame mapped into the slice are used (spec §7
  "Matching"); stage 9 may add a slice-image run later through the same `--dets` input.

## Anti-goals (failure even if it runs)

- The adjudication folder lets the judge tell a model point from a reviewer or mark point (file names, order,
  ring style, ids, anything).
- A point is shown twice because two sources put it a few pixels apart.
- A reviewer's subset contains points from slices that reviewer reviewed, or is handed out before their blind
  list is complete.

## Approaches

1. **Build on the laptop holder of the key; reuse the dot viewer's canvas (chosen).** `symsorter adjudication-build`
   decrypts the key through `gpg --decrypt` to a pipe (plaintext never on disk), writes a judge folder with
   only images + `points.json`, and a gpg-encrypted `points_key.jsonl.gpg` mapping each point to its sources.
   The window is a new dialog on the dot viewer's zoom/pan canvas with a ring overlay and the reference-cell
   answer picker. Same code for LAKE (test key on deepthinker) and sealed (Nick's laptop).
2. Build on deepthinker with a decrypted key: rejected for sealed sets (nothing on deepthinker may decrypt).
3. A separate web/Jupyter tool: rejected; reviewers already use the SymSorter window and its controls.

## Design

**Points (`adjudication-build --set DIR --reviews DIR... --dets DIR --thr-floor 0.3 --out DIR --gpg-recipient ID`):**
- Sources per slice, all in slice pixels: every reviewer dot; Oceane/LAKE marks (look-frame mark if there is
  one, else each animal's marks projected through the poses to the look frame, using the key's pose source and
  offset); model detections on the look frame with score ≥ floor (default 0.3, so precision can be reported at
  0.3/0.5/0.7), point = box centre.
- Cluster all sources on a slice by single linkage at 25 px (½ median turtle length). One cluster = one point
  at the cluster's median position; a detection box grown 8 px that contains a dot joins that dot's cluster.
- A point is **disputed** unless every observer who looked agrees it is an animal: on a double-reviewed slice
  both reviewers dotted it; on a single slice the reviewer dotted it and the model found it (≥ floor).
  Oceane's mark alone, a model-only detection, a one-of-two reviewer dot are all disputed.
- **Controls:** 10% of the agreed points, drawn with `os.urandom`, mixed in.
- Order: shuffled across slices (`os.urandom`).
- Judge folder: `project.json` (`symsorter.adjudication_project/1`: set uuid, adjudication uuid, judge,
  points `[{point: uuid4, image: "images/<image uuid>.jpg", x, y}]`), `images/` (copies of the slice images
  renamed to fresh uuids per adjudication, so a slice uuid cannot be looked up), `legend/` (as dots).
- `points_key.jsonl.gpg` (encrypted): per point → slice uuid, sources (reviewer review uuids, mark ids,
  detection score), control flag, cluster members.

**Window (`DotReviewDialog`'s canvas; opened by schema like the dot viewer):** the whole 752 slice fitted,
zoom/pan exactly as the dot viewer, one white-and-black ring (fixed screen size) on the point, no other marks,
no cell box (the cell box would hint at margin points). Status `point k / n · answer: <name>`. Answers by key
and by the reference cell + popup: `1` turtle surface, `2` turtle deep, `3` dugong, `4` ray, `5` shark,
`6` other animal, `N` not an animal, `U` can't tell. Picking an answer saves the row and advances
(`seconds` recorded); `Z` goes back one point and lets the answer be changed (a later row wins).
`adjudication.jsonl` rows: schema, set uuid, adjudication uuid, judge, point, answer, time, seconds.

**Reviewer subsets (`adjudication-subset --adjudication DIR --reviewer-review UUID --n 25 --reviews DIR`):**
refuses unless that reviewer's `review.jsonl` covers their whole slice list; draws n disputed points from
slices not in their list (controls excluded); writes a judge folder for them with the same format (new image
uuids). Their answers come back as `adjudication.jsonl` in that folder.

**Reports (counts only):** points by source pattern, controls, answers; for the agreement check, per class,
deep and surface separately and pooled, agreement with Nick.

## Left to the builder

- Ring colours and size, as long as it reads on water and sand in both themes.
- Code layout inside `symsorter/blind/` (suggested: `adjudicate.py` for points/files, `ui/adjudication.py`).
