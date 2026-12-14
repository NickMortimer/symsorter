# Marks register: one master file of judged marks per survey

Status: draft for Nick's approval. Nothing is built.

## Intent

Nick's decisions about what is in the imagery (turtles he found, things he
rejected, outlines he drew, marks made on slices) are spread over several folders
and tables with nothing joining them. Each new model run therefore puts things in
front of him that he has already judged.

The register is a single source of truth: one file per survey holding every mark
judged so far and how certain it is. Any model's output is compared with it first,
and Nick only looks at what is not already there.

## Decided by Nick

- One master file per survey, not one database. A database may be added later.
- Every existing source goes in: thumbnail sorts, quality-assured marks, slices
  ("I found more turtles in there"), and polygons where he has drawn them.
- All positions are in original picture pixels.
- Each mark keeps the pixel area of its region.
- A rejected thumbnail is a false positive: the detector fired and it was not a
  turtle.
- Sealed surveys get the same master file, but it is not used for analysis at
  this time.
- The thumbnail sorts under `sorted/` were made by the original observer, not
  by Nick.
- "Everything more modern is me": apart from the survey marks and the `sorted/`
  folders, the existing decisions are Nick's.

### Added by Nick on 2026-12-14, during the build

- `turtle_blob` is a deep turtle. `turtle_jbs` is a turtle just below the surface.
- The turtle `view` has three levels: `surface` (obviously at the surface),
  `just_below`, and `deep`. Whether "surface" for analysis means the first one or
  the first two is left open; three levels collapse either way. Built.
- Every imported row keeps the observer's original label in `source_label`, so
  the view can be re-derived. Built.
- Nick will validate everything himself, to start from a firm base. The next
  plan is therefore a validation pass: cut review thumbnails from a survey's
  register entries, and read his answers back as his decisions. Open surveys
  only until the blind comparison is done (my caution; not yet confirmed by him).
- Ground positions are to be included with each mark. This reverses the
  non-goal below and the "no easting or northing is ever written" rule that the
  first plan built and tests. To be done in the next plan as optional row
  fields: easting, northing, coordinate system and method; a better georeference
  is a new row. Positions stay out of command output, reports and the board.
- **Only corrected positions go in** (Nick, 2026-12-14: "import only the
  corrected positions"). The eastings and northings in the existing tables
  (`PointEasting`, `PointNorthing`, the matching tables) come from the old
  processing with the drone's relative altitude and are never imported. Each
  position is computed fresh from the mark's pixel position with the corrected
  height for its flight, and the row records the height used, the offset applied
  and the method. Each flight has its own offset (3 to 12 m found so far; about
  7 m on LAKE). A flight with no corrected height gets no position. The
  correction is not final (a drift remains, cause open, board 2026-12-09), so
  positions are provisional and are recomputed as new rows when it improves.
- **Pose table and calibration file** (Nick, 2026-12-14). The inputs to a
  position live in one pose table per survey, beside the register, one row per
  photo: camera position and its source (RTK fixed, RTK float or ordinary GNSS,
  decided per photo; RTK is used when a fixed solution exists), height above
  the water with the raw height, offset and method, heading, gimbal angles, the
  calibration used, and a version. A mark row keeps its pixel position, the
  computed position and the pose version it came from; pose values are not
  copied into mark rows. A camera calibration file sits next to the pose table
  when Nick can supply one ("if I can sort that"); pose rows name it and its
  hash. Until then the calibration is the one written in each photo's metadata
  (calibrated focal length, optical centre, dewarp data), recorded as such.
  LAKE has no RTK: all 2,316 photos have RtkFlag 16.
- **Two image modes, two calibrations** (Nick, 2026-12-14). The drone saves
  photos either with its lens correction already applied or without it. A
  supplied calibration therefore comes as two: one for uncorrected photos and
  one for corrected photos. The pose row records the photo's mode (from the
  photo's own dewarp flag) and names the calibration for that mode; applying a
  distortion model to a photo that is already corrected is an error the tool
  must refuse. Mark pixel positions always refer to the photo as stored.

## Goals

1. A model box that lands on a judged mark is answered by the register without
   Nick seeing it again.
2. The history of every mark is kept: who called it what, when, and from where.
3. A survey's marks travel with the survey, so an agent given only open survey
   folders can never read a sealed survey's marks.
4. Importing is repeatable: running an import twice adds nothing the second time.

## Non-goals

- ~~Geographic positions.~~ Reversed by Nick on 2026-12-14; see above. Pixel
  positions remain the primary record.
- Accepting or rejecting anything automatically. Models and agents propose; a
  mark enters when a person's decision is recorded.
- Building training sets. A later tool may read the register to do that.
- A server database.

## Anti-goals

- A second copy of the truth. Once a source is imported, the register is what
  tools read to learn what is at a spot. The old sorting tables stay as history.
  The viewers' own working files (below) are tool state, not truth.
- Any command that prints, counts per survey, or exports a sealed survey's marks.

## Approaches considered

1. **Master file per survey, plus a rebuildable index (chosen).** Sealing stays
   physical, plain files copy between the laptop and the RAID with the existing
   sync scripts, and cross-survey queries come from an index built on demand.
2. **One SQLite database for everything.** Easiest to query, but holds sealed and
   open marks in one file and does not survive being edited on two machines.
3. **A server database.** Solves two machines, but is a service to run and back
   up for at most a few hundred thousand rows.

Nick picked 1 "for now".

## The file

`marks_register.jsonl` in each survey's own folder, beside its images. One JSON
object per line. Lines are only ever appended.

The first line is a header: `{"schema": "symsorter.marks_register/1", "survey":
"<flight name>"}`.

Every other line is one decision about one spot in one image:

| Field | Meaning |
|---|---|
| `row_id` | unique id of this line |
| `entry_id` | id of the spot. Later lines with the same `entry_id` replace earlier ones as the current call; the earlier lines remain as history |
| `image` | original picture file stem |
| `shape` | `point`, `box` or `polygon`, as the mark was made |
| `points` | the shape, in original picture pixels |
| `bbox` | `[x1, y1, x2, y2]` bounding box of the shape; null for a point |
| `area_px` | area of the shape in pixels: polygon area for a polygon, box area for a box, null for a point |
| `bbox_area_px` | area of `bbox`; null for a point |
| `label` | what it was called, from the classes file below |
| `view` | `surface`, `just_below`, `deep` or null. Turtles only |
| `false_positive` | true when the row records a detector firing on something that is not a turtle |
| `certainty` | `original`, `checked`, `settled` or `unsure` (below) |
| `by` | reviewer id from the `R-XXXX` registry in `symsorter/blind/reviewers.py`, or `observer` for the original survey marks |
| `time` | when the decision was made if the source records it, otherwise the import time with `time_is_import: true` |
| `source` | `{kind, ref}`: where the row came from, and a stable reference inside that source |
| `detector` | `{model, score}` when the spot was first proposed by a model; otherwise null |
| `group_id` | same-animal group across overlapping frames, when known |
| `note` | free text |
| `retracted` | true on a line that withdraws its `entry_id` |

**Certainty** records how a mark was checked, not a number:

- `original`: an original observer mark nobody has re-checked.
- `checked`: judged once by a reviewer.
- `settled`: judged by two people, or adjudicated.
- `unsure`: looked at and left undecided.

**Labels** come from one classes file kept in the repo. It starts with `turtle`
and the classes already used in the sorted folders: `beach`, `benthic`, `boat`,
`ocean`, `waves`, `ray`, `shark`, `dugong`, `dolphin`, plus `not_of_interest` for
a rejection with no stated reason. Surface and deep are the `view` of a turtle,
not labels, which matches the existing class rules.

### Reading the current state (my call)

File order carries no meaning, so two copies that hold the same lines always
read the same. For each `entry_id`, ignoring retracted lines:

- **The call** (`label`, `view`, `false_positive`, `certainty`) comes from the
  line with the highest rank: `settled` 3, `checked` and `unsure` 2, `original`
  1. Within a rank the latest `time` wins, then the larger `row_id`.
- **The shape** is resolved separately: a polygon beats a box, a box beats a
  point; within one kind the latest wins. So a re-checked observer point keeps
  the outline someone drew later, and importing sources in a different order
  changes nothing.
- When two reviewers' `checked` lines disagree on the label, the entry reads as
  `unsure` with `conflict: true` until an adjudication line settles it.

`settled` is written only by an adjudication, or when two different registered
reviewers have the same call on an entry. An observer mark plus one reviewer is
`checked`, not `settled`.

## Sources to import

Each importer converts one existing source into rows, sets `source.kind`, and
uses a `source.ref` that is stable, so a second import recognises what it has
already written.

| `source.kind` | Where it is today | Certainty | Notes |
|---|---|---|---|
| `survey_mark` | LabelMe files beside the images in each survey folder | `original` | `by: observer`. A circle is stored as a point at its centre. Labels with `yolo` in the name are detector finds someone accepted: imported with `detector` set |
| `sorted_thumb` | `sorted/<class>/…` thumbnails in the sorting folder; `training/thumb_roi.csv` gives the frame box for the turtle ones | `checked` | non-turtle folders import with `false_positive: true`. `by: observer`: Nick says the original observer made these sorts, the same person as the survey marks, so a sorted thumbnail and her survey mark on one spot never count as two people |
| `grid_label` | `classifications.json` files saved by the grid | `checked` | only where the thumbnail traces to a frame box |
| `slice_tile_mark` | LabelMe files beside the older 640 px detector slices; the tile's frame offset is in its file name | `checked` | converted by adding the offset |
| `slice_review` | `review.jsonl` and `outlines.jsonl` from the slice review viewer, already in original picture pixels | `checked` | |
| `outline` | `*_224px.json` beside thumbnails, in thumbnail pixels | `checked` | locked outlines only; unlocked SAM drafts are model proposals and are skipped. Converted with the existing thumbnail-to-frame mapping |
| `review` | review-session `decisions.jsonl` and dot-review answer files | `checked`, or `settled` after adjudication | a candidate shown on a screen that was confirmed and left unlabelled becomes a `false_positive` row; a carried or never-shown candidate writes nothing |

`manual_turtle_finds.csv` in the sorting folder is not a source. Its rows point
back at the survey-folder LabelMe files, so it is a table derived from
`survey_mark`. The importer uses it only as a cross-check of counts.

**Who a row is by.** If the source file records a reviewer, that reviewer.
Otherwise `observer` for `survey_mark` and `sorted_thumb`, and Nick's registry
id for `grid_label`, `slice_tile_mark`, `slice_review`, `outline` and `review`.

Not confirmed: whether the surface or deep `view` of a sorted turtle thumbnail
was the observer's call or a later one of Nick's. Until he says, it imports as
the observer's.

When two sources describe the same spot (for example a sorted thumbnail and its
outline, or a manual find and an observer mark), the importer gives them the same
`entry_id`. The rule is the matching rule below.

`group_id` is carried from `manual_yolo_otu_matches.csv` and
`manual_otu_yolo_exclude.csv` in the sorting folder (column `turtle_group_id`),
joined on image stem and mark points. Their easting and northing columns are not
copied. `group_id` may be left null in the first build.

## Matching

A detection box and a register entry are the same spot when they are in the same
image and either:

- the entry is a point and the point lies inside the box, or
- the entry has a `bbox` and the centre of either box lies inside the other.

This rule is my call. It is fixed in code and recorded in every match output, so
results from different runs are comparable.

When an importer joins two sources, the same rule applies, plus one for two
points: they are the same spot when they are within `POINT_MERGE_PX` of each
other. A mark joins at most one entry, the nearest, and joins never chain: a
mark that would link two existing entries joins neither and is written as its
own entry with `note: "ambiguous join"`.

`POINT_MERGE_PX` is not chosen yet. Animals here can be under 20 px across and
some surveys are dense, so the builder measures nearest-neighbour distances
between marks on one open survey, proposes a value, and shows Nick a dry-run
count of joins before it is fixed.

## Commands

All are `symsorter` subcommands. Only these commands write to a register.

- `marks-import --source <kind> …`: import one source. Prints counts only.
  `--dry-run` writes nothing.
- `marks-check`: validate a register file against the schema.
- `marks-match --detections <file> --survey <folder>`: sort a model's detections
  into `known` (matches an entry, with the entry's current call), `new` (matches
  nothing) and `missed` (current turtle entries no detection matches). Writes the
  three tables and, on request, thumbnails for `new`.
- `marks-add`: append decisions made in the sorting tool or a review session.
  The grid, slice and dot viewers call this on save, in addition to writing
  their own working files (`classifications.json`, `review.jsonl`,
  `decisions.jsonl` and so on). Those files keep their formats, because session
  resume and `marine_objects` depend on them. They are the viewer's state; the
  register is the record of what is at each spot.
- `marks-match` reads detections in the `<flight>.jsonl` format that
  `symsorter/review/build.py` already reads.
- `marks-index --out <file.sqlite>`: build a throwaway database across open
  surveys for cross-survey questions.

## Sealed surveys

- The same importers write `marks_register.jsonl` into each sealed survey's
  folder. The header carries `"sealed": true`.
- While importing a sealed survey the tool prints nothing but a total across all
  sealed surveys.
- `marks-match` and `marks-index` refuse a survey that is on the sealed list.
  There is no override flag; a survey leaves the seal by being removed from the
  list, which is Nick's act.
- `sealed_surveys.txt` remains the authority, read with the existing
  `read_id_list`.

**Decided by Nick, 2026-12-14.** `AGENTS.md` says no agent opens, lists or reads
a sealed survey folder, so:

1. *Who runs the sealed import.* Agents build and test the importers on made-up
   data and on open surveys only. Nick runs the sealed import himself with one
   command. `marks-check` and the two-machine merge may run on a sealed register
   because they print nothing about its contents; `marks-add` refuses a sealed
   survey.
2. *The mixed tables.* The sorting folder's tables and thumbnail folders hold
   sealed and open surveys together. The importer reads only the flight name of
   each row first, and drops sealed rows before reading anything else in them.
   An agent running an open-survey import therefore handles sealed rows in
   memory but never sees or prints them.

## Two machines

The RAID copy in the survey folder is the master. The existing sync scripts
replace whole files and assume one writer, so they are not used for the
register.

- On the laptop, `marks-add` never writes into a survey folder, which may be on
  a drive that is not plugged in. It appends to an outbox,
  `~/proj/marks_outbox/<flight>.jsonl`.
- A new `scripts/marks-sync` sends outbox lines to deepthinker, where they are
  merged into the survey's register as a union of lines by `row_id`, and pulls
  the merged registers of open surveys back for reading.
- Because reading does not depend on file order, the result is the same on both
  machines.

## Build order

1. File format, `marks-check`, and the importers for `survey_mark`,
   `sorted_thumb` and `grid_label`, on open surveys.
2. `slice_tile_mark`, `slice_review`, `outline` and `review` importers.
3. `marks-match`.
4. Sealed surveys, `marks-index`, and the two-machine merge.
5. `marks-add` wired into the viewers.

## Not yet verified

These are assumptions from reading folder listings and file headers. The builder
must confirm each before relying on it, and stop if one is wrong.

- That every thumbnail under `sorted/` can be traced to its frame box. This is
  known for the 6,937 turtle thumbnails in `thumb_roi.csv`; for the non-turtle
  folders the route is assumed to be the frame stem and detection number in the
  file name.
- The format of the LabelMe files beside the slices.
- That `manual_turtle_finds.csv` is fully derived from the survey-folder LabelMe
  files.
- Where review decisions for surveys other than LAKE are kept.

## Left to the builder

- Module layout inside `symsorter/`.
- How `entry_id` and `row_id` are generated.
- Exact console wording.
