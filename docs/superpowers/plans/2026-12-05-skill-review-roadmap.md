# Skill review roadmap: from the sealed surveys to a final, honest model result

Date 2026-12-05. Owner: Nick. Lead: Claude (plans, reviews, merges). Builders: Cursor / Grok workers.
Detail lives in `docs/superpowers/specs/2026-12-05-blind-skill-slices-design.md` (the slicer) and
`2026-12-05-blind-slices.md` (its build plan). This page is how the pieces fit together, in order.

## The two questions

1. **How good is the model?** Recall (deep / surface), false alarms, and the turtles every human misses,
   each with a ±. Answered by the **blind skill benchmark**: about 1,920 sampled slices from the sealed
   surveys, dot-reviewed blind by 4 people.
2. **How many turtles are there?** Answered by the **whole-survey run**: the final model over every frame of
   each sealed survey, de-duplicated on the ground, then corrected with the benchmark's recall and
   false-alarm rate.

## Rules that hold throughout

- **Never train on sealed.** No sealed image, review, score, slice or key ever goes into training. Scoring
  sealed images with a trained model is fine, and only Nick runs it.
- **Choose on unsealed, report on sealed (option 1, Nick 2026-12-05).** Models and thresholds are compared and
  chosen on LAKE and open validation surveys. The sealed benchmark scores **one frozen final model, once**.
  Any later model is tested on LAKE; scoring it on the benchmark is a deliberate, recorded act.
- **No agent opens sealed folders** or sees their images, names or coordinates. The key is encrypted to
  gpg `4481573FD2F788E0`; only Nick's laptop can open it.
- GRAV is out (mating aggregations), and so are beach/boat cells and cells no frame covers well.

## Provenance (Nick 2026-12-05)

Every result names the model it is for, and every model that produced a result is kept.
- **Frozen models** live in `~/proj/models/frozen/<name>-<sha12>/` (read-only, never deleted): `weights.pt`
  + `model.json` card (sha256, training run and training lists with their sha256, the LAKE scores that chose
  it, date). Results cite the card, never a bare path.
- **The slice set is documented** by `set.json` + `README.md` in the set folder: set uuid, symsorter commit,
  predictor card, golden versions, all sampling parameters, reviewer review uuids, file checksums. The same
  set uuid is in the report, the key, every reviewer project and every review row.
- **Every benchmark scoring** records set uuid + model card + threshold in `<set>/benchmark_uses.jsonl`.
- Back up the set folder (including `key.jsonl.gpg`) and `~/proj/models/frozen/` off deepthinker.

## Stages

| # | Stage | Who | Output | Depends on |
|---|-------|-----|--------|------------|
| 0 | GPU back on the bus (reboot) | Nick | working 4090 | — |
| 1 | **Pick the detector** on LAKE: score r03a / r03a_ema / r03b / r03b_ema with `compare_ibenthos.py`, compare with thumbboxes at matched false-alarm rate, deep recall first | Claude | chosen checkpoint + threshold, frozen with a model card | 0 |
| 2 | **Pick the cell predictor** on LAKE: train the slice model (DINO features of a 752 window → turtle probability) on unsealed reviewed slices r01–r03 + blanks; compare with the detector's max score by how well each ranks LAKE turtle cells above empty ones (overall and deep) | Claude | predictor choice; slice model frozen with a card if chosen | 1 |
| 3 | **Build the slicer** (plan tasks 1–8; plus task 9 "score cells with the slice model" if stage 2 picks it) and the LAKE smoke test | Cursor, reviewed by Claude | `symsorter blind-slices` + dot viewer on `feat/blind-slices` | — (parallel with 1–2) |
| 4 | **Provenance check**: the training lists of the chosen detector and slice model contain no sealed survey | Claude | a pass/fail report (counts only) | 1, 2 |
| 5 | **Score the sealed surveys**: wrapper over `predict_fast.py` for every frame of each sealed, non-GRAV survey → `<dets-dir>/<flight>.jsonl` | Nick runs, Claude writes the wrapper | detections per survey + `manifest.json` tying them to the card | 1, 4 |
| 6 | **Make the set**: `symsorter blind-slices --gpg-recipient 4481573FD2F788E0 ...` | Nick | 4 reviewer folders, `slices.csv`, `key.jsonl.gpg`, `report.json` | 3, 5 |
| 7 | **Blind review**: each reviewer opens their folder in the dot viewer; about 600 slices in sessions of ~150 (3½–5 h each); `review.jsonl` synced back | Reviewers | dots per slice | 6 |
| 8 | **Analysis plan + code** (separate plan, spec §7): match dots, Horvitz–Thompson, Chapman deep/surface, bootstrap by survey | Claude plans, Cursor builds | analysis CLI | 7 |
| 8a | **Adjudication** (spec §7a): one disputed point at a time on the whole slice, source hidden, ~10% agreed points as controls; not done by one of the four reviewers | Nick (adjudicator); the 4 reviewers repeat a random ~100 points (≈25 each, after their blind list is done, never from their own slices) to measure agreement | `adjudication.jsonl` | 7, 8 |
| 9 | **Final model score**: the frozen stage-1 model run on the slice images, scored once | Nick runs | recall / precision against adjudicated truth / missed-by-all, with ±; logged in `benchmark_uses.jsonl` | 8a |
| 10 | **Oceane comparison**: Nick unlocks the key on the laptop; her marks are mapped into the slices | Nick | her miss rate, with ± | 7, 8 |
| 11 | **Whole-survey count** (marine_objects counting pipeline): final model over every sealed frame, georeferenced de-duplication with the per-flight height correction, counts corrected by stage 9's recall and false-alarm rate | marine_objects agent + Nick | corrected count per survey with interval; set against Oceane's corrected count | 9, 10 |

The critical path is 0 → 1 → (2) → 4 → 5 → 6 → 7. Stage 3 runs alongside 1–2 now. Stage 7 is the long one
(reviewer time), and stage 8 can be built while it runs.

## Optional experiments (not on the critical path)

- **Raw vs dewarped frames for finding turtles** (Nick 2026-12-05). Slices stay raw crops (no resampling;
  geometry is handled by the lens model). On LAKE only: run the chosen model on raw and on dewarped frames
  and compare recall against the LAKE marks, split by distance from the frame centre. Retraining on dewarped
  data only if a clear edge effect shows. Needs the GPU.
- **Nick's OpenCV calibrations.** Nick is finding the calibrations he made with OpenCV. When found: add
  `--calibration FILE` matched by camera serial (EXIF `SerialNumber`), priority Nick's calibration >
  DJI `DewarpData` (k applied only when `DewarpFlag` is 0) > nominal, and compare them on LAKE by the
  repeat-mark ground spread; the lower spread becomes the default. The key records the source per survey.

## Decisions taken

- Sampling: ground cells, most-nadir look, strata M/N/R, defensive mixture (λ 0.3), sequential Poisson order
  so a reviewer can stop anywhere; 25% double review over 6 pairs (spec §1–4).
- Predictor: detector score by default; the slice model replaces it only if it clearly wins on LAKE (stage 2).
  Either way the estimates stay unbiased; the predictor only sets their precision.
- Model selection uses unsealed data only; the sealed benchmark is used once per final model (option 1).
- Counting from whole surveys belongs to marine_objects; this repo produces the benchmark and the skill numbers.

## Still open

- The four reviewers' names (the CLI takes `--reviewers a,b,c,d`): four people other than Nick (Nick adjudicates, 2026-12-05).
- Stage 2's outcome, and with it whether build task 9 exists.
- The analysis plan (stage 8), written once the set exists.
- A board NOTE to marine_objects before the new schemas are pushed (Claude), and a later one when stage 11
  starts.
