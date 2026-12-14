# Marks register: probe on LAKE (Task 9 findings)

Run 2026-12-14 on `LAKE_20230502T1441` only (released from the seal). Nothing was
written to the survey folder. The sealed list loaded cleanly, so every entry in
it parses as a flight name.

## Survey-mark import, dry run

| | |
|---|---|
| Rows that would be written | 554 |
| Unreadable files, skipped shapes, ambiguous joins | 0, 0, 0 |
| Unmapped labels (no row written) | `done` 2,310; `human` 137; `fish_school` 1 |

All marks are LabelMe circles, stored as points at their centre.

| Label in the survey folder | Marks | Imports as |
|---|---|---|
| `turtle_deep` | 366 | turtle, deep |
| `turtle_surface` | 166 | turtle, surface |
| `ray` | 15 | ray |
| `dugong` | 6 | dugong |
| `shark` | 1 | shark |
| `done` | 2,310 | not mapped |
| `human` | 137 | not mapped |
| `fish_school` | 1 | not mapped |

The folder holds 532 turtle marks. The LAKE evaluation uses 525 (360 deep, 165
surface) after the 2 December review changed 7. Those review changes are not in
the survey folder's mark files, so they are not in this import.

## Point spacing

- 554 point marks on 420 images; 245 marks share an image with another mark.
- Nearest-neighbour distance between marks in one image: minimum 25.6 px, 1st
  percentile 35.2 px, 5th percentile 47.0 px, median 1,644 px.
- Pairs closer than 20 px: 0. Closer than 30 px: 1. Closer than 50 px: 7.
- Median box of LAKE's sorted turtle thumbnails with a known box: 31 x 30 px
  (45 thumbnails).

Proposed `POINT_MERGE_PX`: **17** (half the 1st-percentile spacing, under the
median box side). It would join no two of Oceane's own marks on LAKE. LAKE is one
survey; a dense survey could differ.

## Rejected thumbnails: can they be traced to a box?

LAKE thumbnails under `sorted/`: benthic 2,328; ocean 325; turtle-surface 222;
turtle-deep 186; beach 142; waves 103; dugong 7; boat 5; ray 4; shark 4.

**Not by the route the plan assumed.** The detector label files under
`yolo_finds/LAKE_20230502T1441/images/` hold `turtle_3_yolo` rectangles, but a
thumbnail's detection number does not index them:

- For the 45 LAKE turtle thumbnails whose box is known from `thumb_roi.csv`,
  only 2 boxes appear anywhere in the frame's label file; 38 do not; 5 frames
  have no label file.
- Across all LAKE thumbnails, the detection number is beyond the number of
  shapes in the label file for 343 of 1,416 frames.

So those label files come from a different detector run than the thumbnails.

The table that does hold the boxes is named in the training folder's own stats
file: `thumb_roi.csv` was built from "Timor2 `*_crops_metadata.csv`" (full-frame
detector boxes). No file of that name is on deepthinker outside the survey
folders, and none is in LAKE's folder. It is presumably on the Timor2 drive.

Also: `thumb_roi.csv` covers only 45 of LAKE's 408 sorted turtle thumbnails
(it is the training subset), so most sorted turtle thumbnails have no box here
either.

## `manual_turtle_finds.csv` is not a plain copy of the survey marks

For LAKE it has 570 rows; 525 have the same image and position as a mark in the
survey folder. The differences:

- It keeps finer labels that the survey folder has merged into `turtle_surface`:
  `turtle_surface` 97, `turtle_jbs` 50, `turtle_diving` 19 (97 + 50 + 19 = 166).
- It has 38 `turtle_blob` rectangles that are not in the survey folder.

The design said this table would not be imported. That loses the finer labels
and the 38 blob rectangles.

## A limit found during the build

The commands take the survey name from the folder path as given. A symlink with
an open survey's name that points at a sealed folder would pass the gate.

## Questions for Nick

1. Label mapping: what should `done`, `human` and `fish_school` become? Proposed:
   `done` is a per-frame "reviewed" marker and is not a mark (skip it without
   reporting); `human` and `fish_school` become labels of their own.
2. `POINT_MERGE_PX` = 17?
3. Where are the `*_crops_metadata.csv` files? Without them, rejections and most
   sorted turtle thumbnails cannot be given a box.
4. Should `turtle_jbs`, `turtle_diving` and `turtle_blob` be kept? If so,
   `manual_turtle_finds.csv` becomes a source after all.
5. Should the 2 December LAKE review (7 marks changed) be imported as Nick's
   decisions in plan 2?
6. The symlink limit: should the tools only accept survey folders under a fixed
   list of survey roots?
