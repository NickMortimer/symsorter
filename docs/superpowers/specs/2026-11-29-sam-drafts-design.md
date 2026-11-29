# SAM outline drafts from the original box, and sealed thumbs in the viewer

Date: 2026-11-29. Branch: `feat/sam-drafts` (based on `feat/slice-review`).

## Why

Nick has to outline the training thumbs before marine_count can build slices. The deep class
has 4,576 thumbs and only 22 outline files; surface has 2,361 thumbs and 1,222 outline files.
Drawing each outline by hand is slow. SAM drafts give him outlines to correct instead.

SAM does a poor job when it is asked to segment the whole 224 px thumb. It does well when it is
prompted with the turtle's original detection box, so the drafts must use that box.

Sealed surveys are held out for evaluation. Nick must never spend time annotating them, and he
needs to see at a glance whether a thumb is from a sealed survey. Dropped surveys (marine_objects
`config/dropped_surveys.txt`, already honoured by marine_count's `--dropped`) are out of the
dataset altogether, so annotating them is wasted work too. `NEDS_20190527T0925` was added to
that list on 2026-11-29: an early P4 flight where two photo streams were merged and capture
times clash.

The run happens on deepthinker, which has an RTX 4090; the laptop's GPU is too slow. The thumbs
and ROI CSV only live on the laptop, so they are copied up, and the drafts come back as one zip.

## Goals

1. A batch command that writes SAM draft outlines for training thumbs that need them, prompted
   with each turtle's original box from the thumb ROI CSV.
2. A laptop command that merges the returned drafts into the thumb folders without touching any
   existing outline.
3. The Outline viewer knows the sealed list: it marks sealed thumbs clearly, refuses edits to
   them, and skips them when moving to the next thumb that needs work.

## Non-goals

- No change to `outline-export-contract`, the outline JSON format, or anything marine_objects
  reads. Drafts are ordinary unlocked LabelMe polygons; only locked outlines are exported.
- No SAM on full-resolution frames. The thumb is a native-resolution crop of the frame, so the
  pixels are the same.
- No new npz or copy of the thumb collection.
- Work assignment to other users. Nick expects the sealed list to grow into a general
  "what this user may work on" list later; keep the list handling in one place so that is easy,
  but build only the sealed case now.

## Anti-goals (would make this a failure even if it works)

- Changing, replacing or duplicating any outline that already exists, unless Nick asks with an
  explicit flag. Locked outlines are never changed, even with the flag.
- Drafting, or letting him edit, anything from a sealed survey.
- Asking him to approve the same turtle twice.

## Rules

### Which thumbs get a draft

A thumb gets a draft only when all of these hold:

- It has an `ok` row in the ROI CSV (that row gives the box, the flight and the crop window).
- Its flight is not on the sealed list or the dropped list (`--dropped`, optional, same
  format and same matching).
- Its flight is not on the sealed list. Matching is the same as `outline-export-contract`: the
  last path part of each sealed id (`AU/MANGB/MANGB_20201029T1059` → `MANGB_20201029T1059`)
  compared with the CSV's `flight` column. Reuse that code, don't copy it.
- Its sidecar JSON (`foo_224px.json` next to `foo_224px.jpg`) has no turtle polygon.
  A JSON that holds only boxes or nothing still counts as "no outline".

`--redo-drafts` also allows thumbs whose turtle polygons are all unlocked drafts; those drafts
are regenerated from scratch under the current rules (so a neighbour that now has its own thumb
is dropped from this one). A thumb with any locked polygon is always skipped. The merge takes
its own `--redo-drafts`; it is not read from the zip.

"Turtle polygon" means what the existing helpers in `export_labelme.py` count (label `turtle`,
polygon shape). Drafts use the same label.

### What SAM is asked to draw: each turtle once

- The prompt is the thumb's own ROI box, moved into thumb pixels by subtracting the crop
  window (`crop_window_for_row`), and clamped to the thumb.
- `crop_window_for_row` needs the frame's size, because the 224 window is clamped at frame
  edges, and the ROI CSV has no size. Two drones were used, with different cameras and
  settings: a P4 (camera `FC6310`, 4864x3648 or 5472x3648 depending on the aspect setting) and
  a P4RTK (`FC6310R`, 5472x3648). About 4,000 of the 4,328 training frames are P4RTK. Both name
  files `DJIP4_RGB_...`, so the name doesn't say which; don't assume a size. Every training frame is on deepthinker, so the command takes
  `--frames-list`, a text file of frame paths (one per line; `~/proj/slices/check/` holds one,
  gzipped), finds the frame by site + capture time + frame number in the name (falling back
  to site + capture time), and reads the size from the image header. Use only copies over
  1 MB that open. *Builder's call (checked with Nick's data):* capture time is unique per
  frame except where one camera fired twice in a second (seen on 2017 and 2019 P4 flights,
  consecutive frame numbers, e.g. `NEDS_20190527T095415_0442`). So the frame number must match
  when the name has one; the time-only fallback is used only when every copy at that time is
  the same picture. When copies still disagree, skip the thumb and count `ambiguous_frame`.
- Sanity check: crop the frame at the computed window and compare with the thumb (mean
  absolute difference on greyscale). If they don't match, skip the thumb and count
  `window_mismatch` rather than draft against a shifted box. *Builder's call:* threshold.
  No frame found → skip, count `no_frame`.
- Another turtle in view: ROI rows from the same frame (`RoiIndex.same_frame`) whose box
  overlaps this thumb's window (same frame size, same window rule).
  - If that turtle has its own thumb among the input thumbs, it is **not** drafted here. It is
    outlined in its own thumb, so Nick approves each turtle once.
  - If it has no thumb of its own and its box is **wholly inside** this thumb, it **is**
    drafted here with its own box, so it is not left unoutlined.
  - If it has no thumb of its own and is only partly inside, it is not drafted (a clipped box
    gives a clipped outline); count `neighbour_cut`. Slice review on the full frame catches it.
  - "Has its own thumb" means its `crop_basename` is in the set of thumbs passed in, whether or
    not that thumb is sealed or already outlined.
- One SAM call per box; each result becomes one polygon. Flags: `draft: true`, `locked: false`,
  `backend: "sam"`, `source: "roi_box_sam"`, `det_index`, `sam_model`, and
  `prompt_box` (thumb pixels) so a reviewer can see what SAM was given.

Slices need no change: marine_count already places one slice around nearby turtles, carries
every outline it touches, and gives no second slice to a turtle already inside one.

### Sealed thumbs in the viewer

- The sealed list path is a new field in the Set Survey Roots dialog, saved with the survey roots
  and ROI CSV (QSettings, `outline/sealed_list`). Nick will point it at
  `~/slices/sealed_surveys.txt`, which `slices-sync pull` keeps current.
- The dropped list is a second field beside it (`outline/dropped_list`), pointed at
  `~/slices/dropped_surveys.txt`. `slices-sync pull` must also fetch `dropped_surveys.txt`
  (one more include line in `scripts/slices-sync`).
- A thumb's status is one of `sealed`, `dropped`, `open`, or `unknown` (no ROI row, so no
  flight). `dropped` is treated like `sealed` in the viewer, with its own banner text
  ("Dropped survey: not used for training").
  It is worked out by one plain function used by both the batch command and the viewer.
  Move the sealed-id → flight matching out of `outline_export_contract.py` into that shared
  place without changing what the export does. The viewer loads the list leniently: a missing
  or empty file shows a note in the status line and behaves as "no list"; the CLI keeps its
  current error.
- `sealed`: a clear banner in the Outline viewer ("Sealed survey: not for annotation"), editing
  and saving disabled, and Next / Save & Next skip it when skipping done thumbs.
- `unknown`: a quieter note ("Survey unknown: no ROI row"); editing allowed.
- No sealed list set: behave as today.

## How the run works

On the laptop, copy up the thumbs and the ROI CSV (thumb images only, a few tens of MB):

```bash
rsync -a --include='*/' --include='*_224px.jpg' --exclude='*' \
  /Volumes/turtle_apfs/training/deep /Volumes/turtle_apfs/training/surface deep:proj/slices/thumbs/
scp /Volumes/turtle_apfs/training/thumb_roi.csv deep:proj/slices/
```

Existing outline JSONs are copied too (add `--include='*.json'`) so deepthinker can skip outlined
thumbs; the laptop merge checks again regardless.

On deepthinker:

```bash
symsorter outline-sam-drafts --thumbs ~/proj/slices/thumbs/deep --thumbs ~/proj/slices/thumbs/surface \
  --roi-csv ~/proj/slices/thumb_roi.csv --denylist ~/proj/slices/sealed_surveys.txt \
  --dropped ~/proj/slices/dropped_surveys.txt \
  --frames-list ~/proj/slices/check/deepthinker_frames.txt.gz \
  --device cuda --out ~/proj/slices/sam_drafts.zip
```

- `--thumbs` is repeatable; each folder is flat (not recursive), like `outline-export-contract`.
- The zip holds one JSON per drafted thumb at `<thumbs folder name>/<thumb stem>.json`
  (e.g. `deep/050_..._224px.json`) and a `report.json` with counts: `drafted`, `polygons`,
  `extra_turtles`, `neighbour_cut`, `sealed`, `dropped`, `already_outlined`, `no_roi_row`, `no_frame`,
  `ambiguous_frame`, `window_mismatch`, `sam_failed`, and the model used.
- It never writes into the thumb folders on deepthinker.
- `--limit N` for a trial run; `--sam-model` defaults to the existing `DEFAULT_SAM_MODEL`.

Back on the laptop:

```bash
scp deep:proj/slices/sam_drafts.zip ~/slices/
symsorter outline-merge-drafts --zip ~/slices/sam_drafts.zip \
  --thumbs /Volumes/turtle_apfs/training/deep --thumbs /Volumes/turtle_apfs/training/surface
```

The merge matches zip folder names to the `--thumbs` folder names. For each draft it re-reads
the thumb's JSON **at merge time** and writes only if the thumb still has no turtle polygon
(or, with `--redo-drafts`, only unlocked drafts), so outlines Nick made after the copy are safe.
It keeps any non-polygon shapes already in the JSON. It prints counts: `merged`,
`skipped_has_outline`, `no_thumb`.

## Constraints

- Logic stays out of widgets and is covered by pytest; Qt runs headless with
  `QT_QPA_PLATFORM=offscreen`. SAM is mocked in tests.
- Don't commit model weights.
- Work is pushed to `feat/sam-drafts` on origin and reported on the board.

## Approaches considered

- **Chosen: draft only what's needed, and mark sealed thumbs in the viewer.** The sealed list
  stays the one source of truth, sealed status shows in any view, and nothing extra is copied.
- New npz holding only the required thumbs: a second copy to rebuild whenever the sealed list or
  training set changes, and it would not say whether a thumb seen elsewhere is sealed.
- Move sealed thumbs to their own folder: changes the training folders and is hard to undo.
- Run SAM on the laptop: simpler transfer, but the Mac GPU is too slow. Rejected by Nick.
- Extend `outline-import-boxes --run-sam`: it finds boxes by template matching against
  `yolo_finds` rather than the ROI CSV, has no sealed filter, and appends polygons to outlined
  thumbs. A new command reuses its SAM helper (`sam_polygon`) instead.

## Left to the builder

- Module layout, names of internal functions, and progress output.
- Exact banner styling and where the note sits in the viewer.
- Whether the merge also accepts a folder (an unzipped copy) as well as a zip.
