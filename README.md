# SymSorter

A CLIP/DINO-based image classification and dataset curation tool with a fast desktop GUI.

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.9+-blue.svg)

## Features

- Encode image folders with CLIP, DINOv3 (Transformers), or DINOv3 (timm)
- GUI for high-volume review with keyboard-driven class assignment
- Similarity sorting from a selected image (double-click in GUI)
- Class definitions from YAML, TXT, or NAMES-style files
- Save/reload classifications as COCO-style JSON (`classifications.json`)
- Export YOLO labels from GUI
- Prepare ROI thumbnails from Labelme/X-AnyLabeling datasets
- Write SymSorter class decisions back into source annotation JSON
- Merge many `classifications.json` files into one COCO JSON
- Sort and shard classified images into train-ready folder layouts
- Draft and refine turtle outline polygons on sorted 224×224 thumbs (`outline-draft`, Outline viewer)

## Installation

```bash
git clone https://github.com/NickMortimer/symsorter.git
cd symsorter

# Outline / SAM work lives on this branch until merged:
git checkout cursor/outline-draft-mvp-8c57

python -m venv .venv
source .venv/bin/activate

pip install -e .
# Optional: Ultralytics SAM for outline-draft / in-viewer SAM
pip install -e ".[sam]"
```

Verify:

```bash
symsorter --help
symsorter-gui
```

### Starting SymSorter with the right environment

`scripts/symsorter` runs this checkout with its own `.venv`, whatever shell or conda env is active,
and always uses the code of the checked-out branch (so new commands appear after `git pull` without
reinstalling). It prints the branch and commit it is running.

```bash
scripts/symsorter                                          # GUI
scripts/symsorter gui --slice-project ~/slices/slices_r01  # GUI with options
scripts/symsorter outline-merge-drafts --help              # any CLI command
ln -s "$PWD/scripts/symsorter" ~/bin/ss                    # optional: 'ss' from anywhere
```

## Quick Start

### Workflow A: Classify a Folder of Images

1. Encode image folders (creates per-folder NPZ files like `encoding_clip_000.npz`):

```bash
symsorter encode /path/to/images
```

2. Create class definitions (`classes.yaml` example):

```yaml
classes:
  - name: turtle
    class_id: 7
    keystroke: "5"
    description: "Sea turtle"
  - name: waves
    class_id: 8
    keystroke: "2"
    description: "Water surface"
```

3. Start GUI with a generated NPZ:

```bash
symsorter gui --embeddings-file /path/to/images/encoding_clip_000.npz --class-file classes.yaml
```

4. Classify with keyboard shortcuts and save (`Ctrl+S`).
   This writes COCO-style `classifications.json` next to the NPZ file.

### Workflow B: Labelme/X-AnyLabeling Round Trip

1. Prepare ROI thumbnails from annotation JSON:

```bash
symsorter prepare /path/to/source_dataset --out /path/to/source_dataset/symsorter_prepared
```

2. Encode prepared thumbnails:

```bash
symsorter encode /path/to/source_dataset/symsorter_prepared
```

3. Classify in GUI and save:

```bash
symsorter gui --embeddings-file /path/to/source_dataset/symsorter_prepared/encoding_clip_000.npz --class-file classes.yaml
```

4. Apply SymSorter classes back to original annotation JSON:

```bash
symsorter update-json /path/to/source_dataset/symsorter_prepared --replace-label
```

## CLI Reference

SymSorter uses one main CLI with subcommands:

```bash
symsorter --help
```

Available commands:

- `encode INPUT_DIR`
  - Build or incrementally update per-folder embedding files.
  - Key options: `--pattern`, `--batch-size`, `--crop-size`, `--model-type`
  - Supported `--model-type`: `clip`, `dinov3`, `dinov3_timm`

- `inspect --npz-file PATH`
  - Show keys, embedding shape, dimensions, and metadata in an NPZ.

- `gui`
  - Launch GUI.
  - Options: `--embeddings-file`, `--class-file`, `--survey-root` (repeatable; saved as the frame panel's survey roots)

- `outline-export-frames`
  - Write locked thumb outlines onto the original survey frames. See [Outlines on original frames](#outlines-on-original-frames).

- `similarity EMBEDDINGS_FILE QUERY_IMAGE`
  - Find nearest images to a query image embedding.
  - Options: `--top-k`, `--output-dir`

- `prepare ROOT`
  - Create ROI thumbnails from Labelme/X-AnyLabeling JSON + image pairs.
  - Options: `--out`, `--thumb-size`, `--context-scale`

- `update-json PREPARED_DIR`
  - Apply SymSorter classes from prepared output back to source JSON files.
  - Options: `--source-root`, `--replace-label`

- `sort ROOT OUT`
  - Collect classified images and shard by class into an output tree.
  - Options: `--shard-size`, `--exclude-hidden`, `--link`, `--dry-run`

- `merge-coco ROOT`
  - Merge all nested `classifications.json` files into one COCO JSON.
  - Options: `--out`, `--exclude-hidden`

- `outline-draft` / `outline-import-boxes` — see [Outline mode](#outline-mode-turtle-polygons) below.

- `remap-npz`
  - Rebuild per-shard NPZs under `sorted/` by joining original crop embeddings on filename (no re-encode).
  - Options: `--thumbs`, `--source`, `--npz-name`, `--classes`, `--overwrite`, `--dry-run`, `--limit-shards`
  - Example:
    ```bash
    symsorter remap-npz \
      --thumbs /Volumes/turtle_apfs/sorted \
      --source /Volumes/turtle_apfs/turtle_v01_run02 \
      --npz-name encoding_dinov3_224.npz \
      --overwrite
    ```

## Outline mode (turtle polygons)

Thumb-native LabelMe polygons on sorted **224×224** crops (`foo.jpg` → sibling `foo.json`). No `yolo_finds` mount required for day-to-day editing.

### Setup

```bash
git checkout cursor/outline-draft-mvp-8c57
source .venv/bin/activate
pip install -e ".[sam]"   # needed for SAM draft / in-viewer SAM
```

### Launch GUI on a sorted shard

```bash
symsorter gui --embeddings-file /path/to/sorted/turtle-surface/shard_00001/encoding_….npz
# or open a folder / NPZ from the GUI (Ctrl+O)
```

Optional: `Shift+W` sorts the grid by outline **needs-work** (unlocked/empty first, locked last). `Shift+O` toggles outline overlays on thumbs.

### Outline viewer (`O`)

Select a thumb (or several) and press **`O`** (or the Outline menu). The viewer edits polygons in thumb pixel space.

| Tool | Key | What it does |
|------|-----|----------------|
| **Edit** | `E` | Click a **vertex** to drag · click an **edge** to insert a vertex (then drag) · **double-click** a vertex to delete (keeps ≥3). **No colored fill** while editing so the shell edge stays visible. |
| Add point | `A` | Click near an edge (or on the poly) to insert a vertex. Fill also off. |
| **Lasso (−pts)** | `L` | Remove vertices **inside** a region (keeps ≥3). **Drag** freehand *or* **click** vertices one-by-one. Finish click-lasso by clicking near the **start** point or pressing **Enter**. **Esc** cancels an in-progress lasso; Backspace drops the last click point. |
| Eraser | `R` | Brush-erase nearby vertices. |
| SAM + / box | `P` / `B` | Add a new turtle polygon from a point or box prompt. |
| Del poly | `D` | Click a whole polygon to delete it. |
| Pan | `H` | Drag to pan; wheel zooms at pointer; `F` fits (+10% pad). Alt/right-drag also pans. |
| Peek | hold `Space` | Hides all outlines while held, to see the image under them. |

**Lock & save**

- **`K`** — lock selected polygon as quality=`good` and **auto-save** LabelMe. Locked polys are green, not editable until unlocked (`Shift+K`).
- **`Ctrl+S`** — save without advancing.
- **`N`** / **`Ctrl+Enter`** — **Save & Next**: save, then jump to the next thumb that still needs work (respects `Shift+W` order / unlocked-first).
- **`S`** / “SAM from boxes” — run SAM on imported `turtle_box` rectangles (after `outline-import-boxes`).

Grid prompts (`P`/`B`/`D` outside the viewer) use crop-relative coords when crop zoom is on. `Shift+P` turns outline prompt mode off.

### Draft polygons from the CLI

```bash
# SAM drafts beside each thumb ( Ultralytics; needs [sam] )
symsorter outline-draft \
  --thumbs /path/to/sorted \
  --out /path/to/outline_manifests \
  --backend sam \
  --limit 50

# Also available: --backend box | threshold
# Use --overwrite carefully: skip_json skips any sibling .json (including old length/width lines)
```

Import YOLO/SHAI boxes onto thumbs (for “SAM from boxes” in the viewer):

```bash
symsorter outline-import-boxes \
  --thumbs /Volumes/turtle_apfs/sorted \
  --yolo-finds /Volumes/turtle_apfs/yolo_finds \
  --overwrite --limit 100
# optional: --sam   or press S in the Outline viewer
```

### Outlines on original frames

`outline-export-frames` writes locked turtle polygons from 224×224 thumbs onto the original survey frames. The thumbnail JSON stays the only file that is edited; frame JSON in the output folder is generated and may be overwritten.

```bash
symsorter outline-export-frames \
  --thumbs /Volumes/turtle_apfs/training/surface \
  --thumbs /Volumes/turtle_apfs/training/deep \
  --survey-root /Volumes/turtle_apfs/yolo_finds \
  --survey-root /Volumes/Timor2/surveys \
  --roi-csv /Volumes/turtle_apfs/training/thumb_roi.csv \
  --out /Volumes/turtle_apfs/outlines_on_frames
# optional:
#   --link hard|sym|copy   # default hard; falls back to sym when source and output are on different volumes
#   --overwrite            # without it, an existing frame JSON is left alone (skipped_existing)
#   --dry-run --limit N
```

Output layout:

```text
out/
  {FLIGHT}/
    {stem}.JPG        # hardlink (or symlink/copy) of the original
    {stem}.json       # LabelMe 5.0.1, imagePath "{stem}.JPG", real width/height
  manifest.jsonl      # one row per thumbnail: thumb, view, flight, stem,
                      # crop [l,t,r,b], crop_method, n_locked, status, frame_src
  summary.json        # counts by status and view
```

Each thumbnail is counted in `manifest.jsonl`. Status values:

- `ok`
- `no_locked`
- `no_roi_row` (no CSV row, or a row whose `status` is not `ok`; there is no template-match fallback)
- `frame_missing`
- `skipped_existing`
- `link_failed`

`--link` defaults to `hard`. A hardlink across volumes fails with `EXDEV`, and the command falls back to a symlink. `sym` and `copy` do not fall back.

In the Outline viewer, **Shift+F** (or the Frame button) opens the original-frame panel. It is hidden until you toggle it. **File → Set Survey Roots…** saves the survey roots and the ROI CSV. `symsorter gui --survey-root PATH` (repeatable) replaces the saved survey roots before the window opens. The ROI CSV defaults to `thumb_roi.csv` next to the thumbnail folder when the dialog has not set one. If the frame cannot be located, the panel shows `frame_missing` or `no_roi_row` instead of an image.

### SAM drafts on deepthinker

Drafts are made on the GPU machine from the thumbs and the ROI CSV, then merged on the laptop.
Thumbs from sealed and dropped surveys get no draft, and the Outline viewer shows a banner on them
and allows no edits (set the two list files in **File → Set Survey Roots…**; `slices-sync pull`
fetches `sealed_surveys.txt` and `dropped_surveys.txt`).

The training thumbs and `thumb_roi.csv` already live on deepthinker's RAID, in the training
folder (`$T` below). The laptop is the master copy of the outlines while you work, so push them
first with `scripts/push-outlines`. It sends only the `*_224px.json` sidecars, never overwrites a
newer file on the RAID (`-u`), never deletes anything, and is a dry run unless you add `go`:

```bash
SLICES_HOST=deep scripts/push-outlines      # show what would be sent
SLICES_HOST=deep scripts/push-outlines go   # send it
```

`OUTLINES_SRC` (default `/Volumes/turtle_apfs/training`) and `OUTLINES_DEST` (default the RAID
training folder, `$T` below) override the two ends.

```bash
T=/mnt/raid/fielddata1/Nick/turtle_stuff/symsorter/eb4bcf2a-d4f7-4a87-a71c-37c6c577e378/training
```

On deepthinker (run from a folder outside the repos, e.g. `~/proj/slices/sam`, so the SAM
weights download there):

```bash
symsorter outline-sam-drafts --thumbs $T/deep --thumbs $T/surface --roi-csv $T/thumb_roi.csv \
  --denylist ~/proj/slices/sealed_surveys.txt --dropped ~/proj/slices/dropped_surveys.txt \
  --frames-list ~/proj/slices/check/deepthinker_frames.txt.gz \
  --device cuda --out ~/proj/slices/sam/sam_drafts.zip
```

Always pass **every** training folder together: a second turtle inside a thumb is only left out
when the run can see that turtle's own thumb, which may be in the other folder.

Use `--limit N` for a trial run. The command never writes into the thumb folders. SAM runs on
the 224 px thumb; the frame is only read for its size (header) so the ROI box lands in the right
place near frame edges. `--check-window` also decodes every frame to confirm the thumb is that
crop: slow on the USB RAID, and it found 0 mismatches over 4,328 thumbs, so it is off by default.

Counts include `unreadable_json` (a sidecar JSON that exists but cannot be parsed: never touched), `sam_no_mask` (SAM found no mask, so the near-whole-thumb fallback box is not written), `frame_error` (frame or thumb could not be read; distinct from `window_mismatch`, where the pixels differ) and `sam_failed`. Progress goes to stderr every 100 thumbs. Every skipped thumb is listed in `skipped.jsonl` inside the zip (`thumb`, `folder`, `reason`, `detail`). After 20 consecutive SAM failures the run aborts: the zip is still written with what was drafted, `report.json` has `"aborted": true` and `last_error`, and the command exits 1.

`--redo-drafts` replaces only untouched SAM drafts (never locked or edited outlines); the viewer marks any polygon you move or add as `edited`.

Back on the laptop:

```bash
scp deep:proj/slices/sam/sam_drafts.zip ~/slices/
symsorter outline-merge-drafts --zip ~/slices/sam_drafts.zip \
  --thumbs /Volumes/turtle_apfs/training/deep --thumbs /Volumes/turtle_apfs/training/surface
```

The merge re-reads each thumb's JSON and only writes where the thumb still has no turtle polygon. An unreadable JSON is counted as `skipped_has_outline` and left byte-identical; a malformed zip entry is counted as `bad_entry` and skipped.

### Outline quality notes

- Single class `turtle`. Outline the **animal body** only.
- **Exclude** cast shadows, wake, and **sunglint/glitter** — even on the shell edge. Mild glint on a still-readable carapace is OK; skip (or leave unlocked) when heavy wash makes the edge guesswork.
- Prefer clear surface (then clear deep) for the first cleaned batch; wave/double-flipper / heavy blur cases → leave unlocked or skip.
- Lock (`K`) only when the outline is good enough that you do not want to redo it.

## Scoring sealed surveys (stage 5)

`scripts/blind/score_sealed.py` scores every frame of each survey in a surveys file with the frozen detector. It writes `<dets-dir>/<flight>.jsonl` and `manifest.json` (`symsorter.dets_manifest/1`: card and weights sha256, threshold, `scripts/blind/predict_fast.py` and its git commit, date, and per-flight frame and line counts). A non-zero predictor exit stops the run after that flight's current line count is recorded; the next run resumes it. The predictor's own output goes to `<dets-dir>/logs/<k>.log`. The wrapper prints counts only (`survey k/K: frames N, lines M, complete|incomplete`).

It refuses to start when `weights.pt` beside the card does not match the card's `weights_sha256`, or when `scripts/blind/` or `symsorter/blind/scoring.py` has uncommitted changes. `--thr` defaults to 0.2 and `--exclude` to `*/GRAV/*`. `--limit N` scores at most N frames per flight and leaves that flight incomplete (smoke tests). A survey line that matches no root is counted as missing, the others still run, and the process exits non-zero. The predictor itself runs under `/home/mor582/proj/train/venv-rfdetr/bin/python`.

```bash
/home/mor582/code/symsorter/.venv/bin/python scripts/blind/score_sealed.py \
  --surveys surveys.txt \
  --survey-root ROOT \
  --card ~/proj/models/frozen/r03c-266be6b17ab8/model.json \
  --dets-dir DETS
```

## Blind skill slices

`symsorter blind-slices` draws a probability sample of ground cells from drone surveys and writes a blind slice set for reviewers. Each reviewer folder contains only `project.json` and 752×752 JPEG slices (quality 92, no EXIF). The map from a slice back to its frame is a gpg-encrypted key. Never train on a blind set; score a final model against it once and append that use to `benchmark_uses.jsonl`.

`--dry-run` stops after the strata are built and prints counts only (eligible cells per stratum, what `--budget` would take, frames left out); it writes nothing, not even `--out`. Frames the predictor marked unreadable (an `"error"` dets line) are left out and counted as `frames_unreadable`.

Camera poses come from each survey's `*_survey_area_data.csv` (position from the `LatitudeMrk`/`LongitudeMrk` columns; `Model` and `FocalLength` from one exiftool read per survey). Frames the CSV lacks, and surveys without one, are read with exiftool. The report's `pose_rows` counts rows from each (`csv`, `exif`). `--poses exif` reads every frame with exiftool instead. On LAKE the two agree to within 4 mm of position (the CSV keeps 8 decimal places); 8 of 18,211 cells change stratum at the edges, and the stratum totals are the same.

Do not point the command at a sealed survey. Sealed surveys are listed in `~/proj/slices/sealed_surveys.txt` (`manual=yes`). The default `--exclude '*/GRAV/*'` drops those survey lines without opening them. Development runs use a synthetic survey or the unsealed LAKE survey. `--out` must not already exist, and a dets manifest whose weights hash does not match `--predictor-card` is refused before anything is written.

```bash
symsorter blind-slices \
  --surveys surveys.txt \
  --survey-root ROOT \
  --dets-dir DETS \
  --golden-root ~/proj/review/golden \
  --predictor-card model.json \
  --gpg-recipient KEYID \
  --out SET_DIR
```

`surveys.txt` is one `country/site/flight` per line (`#` starts a comment). The command prints counts and an effort table only: slice reviews, unique slices, doubles, and hours at 20 s and 30 s per reviewer.

## Slice review

Review 624 px slices cut from full drone frames (a `marine_count` slice project) and mark each complete, rejected or skipped. File > **Open Slice Project...**, or `symsorter-gui --slice-project DIR [--survey-root ROOT ...]` (`--survey-root` is repeatable and replaces the project's saved roots, keeping the reviewer name). The first open asks for survey roots (prefilled from Set Survey Roots) and a reviewer name, saved in `project.local.json` (laptop only). Frames are found by flight + stem and must match `frame_wh`; a slice whose frame is missing or the wrong size shows the problem and cannot be saved.

The loop: open the project, check or fix the outlines (add a missed turtle with SAM box `B`, or SAM point `P`), press `C`. Outline the whole turtle even past the slice edge or in the margin. Saving `complete` with any outline not wholly inside the slice never drops it: the slice is re-centred the least distance to hold every outline, the save is refused with a message, and you check the newly uncovered area and press `C` again (the second save writes the new position). If no 624 slice can hold every outline the save is refused; delete the margin outline or reject the slice. Reject and skip still drop outlines that do not touch the slice. `R` re-centres by hand. The window resumes at the next unreviewed slice. Skipped slices count as done for `N`; go back to them with `P` (the title shows the skip count). A slice is only saved once its image is on screen, and holding `C`/`N`/`X`/`Shift+Space` does not repeat. Use **Settings...** in the window to change survey roots or reviewer later (the window keeps its place). Opening a project that is already open raises the existing window.

**Grid search (required for complete).** Every slice is searched in 224 px tiles (624 → 3×3, overlapping 24 px, reading order). A slice opens on the whole slice; `Tab` zooms into tile 1, then each `Tab` / `Shift+Tab` steps to the next / previous tile, and Tab past the last tile returns to the whole slice (`G` toggles whole slice / current tile). Seen tiles are shaded green, the current one is outlined yellow (red on the last tile). With **Auto-complete on Tab after last tile** ticked, Tab on the red tile saves the slice as complete and opens the next one (still refused if a tile was skipped); unticked, it returns to the whole slice. and the title shows `tile k/9 · seen n/9`. A tile counts as seen only once its image is on screen. `C` (and *Save as complete* when leaving with edits) is refused until all 9 tiles are seen; reject and skip are not. Re-centring moves the tiles, so the search starts again. Nothing about the grid is written to `review.jsonl`: `complete` itself means grid-searched.

Keys (same as the Outline viewer wherever the action exists there): `Tab` / `Shift+Tab` next / previous tile · `G` whole slice · `C` or `N` complete (N = save & next, as in the viewer) · hold `Space` to hide all outlines and the grid (release to show them) · `X` reject (optional reason) · `Shift+Space` skip · `→` next unreviewed · `←` previous · `Shift+R` re-centre · `Shift+A` adopt neighbour outlines · tools: `E` edit · `A` add point · `L` lasso · `R` eraser · `P` SAM point · `B` SAM box (drag a box round the turtle) · `D` delete polygon · `H` pan · `F` fit. The slice border is dashed; neighbours are faint.

Export locked thumb outlines for marine_objects (run on the laptop; needs the sealed-survey list, see Sync):

```bash
symsorter outline-export-contract --thumbs DIR [--thumbs DIR2 ...] --roi-csv thumb_roi.csv \
  --survey-root DIR [--survey-root DIR2 ...] --denylist sealed_surveys.txt --out outlines.jsonl
```

It writes locked polygons in full-frame pixels to `outlines.jsonl` and prints counts: `ok` outlines written; `sealed` thumbs skipped because their survey is in the denylist; `no_locked` thumbs with no locked polygon; `no_roi_row` locked thumbs missing from the ROI CSV; `frame_missing` original frame not found under the survey roots; `frame_unreadable` frame found but its header could not be read.

Sync (run on the laptop; each file has one writer, so rsync never conflicts):

```bash
rsync -av deepthinker:<denylist path on deepthinker> ./sealed_surveys.txt   # once, and whenever the seal changes
rsync -av outlines.jsonl deepthinker:/home/mor582/proj/slices/
rsync -av --exclude project.local.json deepthinker:/home/mor582/proj/slices/slices_r01/project.json ./slices_r01/
rsync -av --exclude project.local.json ./slices_r01/review.jsonl deepthinker:/home/mor582/proj/slices/slices_r01/
```

## Marks register

A per-survey, append-only register of judged marks (`marks_register.jsonl` in the survey folder). A mark's pixel position in the original picture is its primary record; a row may also carry a provisional computed ground `position` (see Positions below). Every command needs `--sealed` (the sealed survey list) and refuses a sealed survey before opening it; there is no override. Commands print counts only. Each imported row keeps the original label name in `source_label`, so the surface/deep `view` can be re-derived later. A turtle `view` is one of `surface`, `just_below` or `deep`. Sorted-thumbnail rows take the view from `thumb_roi.csv`.

Working order: `marks-import --source survey_mark`, `marks-import --source sorted_thumb`, `marks-pose`, `marks-locate`, `marks-queue`, label in the grid, `marks-import --source grid_label`. Rerun `marks-locate` after every `marks-pose` and after any import that changes a mark's shape (a changed centre pixel is recomputed, an unchanged one is left alone).

Check a register (prints `ok: N rows, M entries`, or one `line N: <problem>` per bad or duplicated row and exit code 1). Any failure of a marks command is one line on stderr and exit code 1, never a traceback:

```bash
symsorter marks-check /data/ZZZB_20200101T0900/marks_register.jsonl --sealed sealed_surveys.txt
```

Import the observer's marks. Survey marks come first: `--source sorted_thumb` (which also needs `--roi-csv`) is refused until the register has survey-mark rows, unless you pass `--no-survey-marks` for a survey that has none, and `--source survey_mark` is refused once sorted-thumbnail rows exist. Only turtle thumbnails are imported from sorted thumbnails; thumbnails of other classes are not imported yet, because their boxes cannot be traced. Files whose names belong to another flight are skipped and counted (`other_flight`, `unrecognised_names`); `--dry-run` appends nothing; `built:` is the rows built this run, `appended:` those new to the register; exit code 2 if some labels are unmapped, which are listed:

```bash
symsorter marks-import --source survey_mark --survey /data/ZZZB_20200101T0900 --sealed sealed_surveys.txt
```

Sort detections (`{"frame": ..., "dets": [[x1, y1, x2, y2, score], ...]}` per line) into known, new and missed. `--out` must be outside the survey. It writes `known.csv`, `new.csv`, `missed.csv`, `new.jsonl` (new detections only, for the review build) and `match.json`. Detections whose frame is from a sealed survey are dropped without a count; those from another flight (`other_flight`) or with a frame name that does not parse (`unrecognised_names`) are dropped and counted. `--detections` and `--out` may not lie inside a sealed survey's folder. With no register yet, every detection is new:

```bash
symsorter marks-match --detections dets.jsonl --survey /data/ZZZB_20200101T0900 \
  --sealed sealed_surveys.txt --out /data/matches/ZZZB_20200101T0900
```

Validation queue: cut a review thumbnail (224 x 224 px, native resolution, centred on the mark, nothing drawn on it) for every register entry the reviewer has not judged yet. The thumbnails are in random order with random file names, and no file name or table value shows a label, certainty, source or author. `--reviewer` is a registered id (`R-XXXX`); `--out` must be a new or empty folder outside the survey and outside any sealed folder. Nothing is created when there is nothing to queue. Thumbnails carry no metadata from the source photo (no EXIF, XMP, comment or colour profile). `--seed` makes the order and file names repeatable. A queue build that fails partway (for example in the encoder) leaves a partial `--out` folder; rerun into a new folder. `--out` gets the thumbnails, `encoding_dinov3_000.npz`, `classes.yaml`, `review.json` (so the grid stamps saved labels with the reviewer) and `marks_queue.json` (the table that maps thumbnails back to entries). The reviewer opens the npz in the grid and loads `classes.yaml`:

```bash
symsorter marks-queue --survey /data/ZZZB_20200101T0900 --sealed sealed_surveys.txt \
  --reviewer R-AAAA --out /data/queues/ZZZB_20200101T0900_R-AAAA
```

Read a reviewer's answers back from the grid: each judged thumbnail becomes one row on the entry it was cut from (`--queue` is the folder holding `marks_queue.json`, `--labels` the `classifications.json` the grid saved, `--reviewer` the registered id; it must match the queue and the labels file). `grid_label` rows can be imported at any time after the entries exist. Answers other than `unsure` are `checked`; `unsure` keeps the entry's current call. For grid_label, `built:` is the number of answers read and `appended:` the number of new rows. Running the same import again appends nothing; an answer that differs from the reviewer's latest one on that entry (including a change back to an earlier answer) appends a new row. The labels file must carry the reviewer's id (the grid stamps it from `review.json`) unless you pass `--allow-unstamped`, and an unknown class is listed and exits 2. An entry is `settled` when two different registered reviewers have checked it with the same label and view; two reviewers conflict only when they disagree on the label or on false positive, which makes the entry a conflict, shown as `unsure`; a disagreement on the view alone is not a conflict: the entry stays `checked`, with the view of the later check:

```bash
symsorter marks-import --source grid_label --survey /data/ZZZB_20200101T0900 --sealed sealed_surveys.txt \
  --labels /data/queues/R-AAAA/classifications.json --queue /data/queues/R-AAAA --reviewer R-AAAA
```

Pose table: `marks-pose` appends one row per photo to `marks_pose.jsonl` beside the register. Each row holds the camera position (WGS84 and UTM, from `LatitudeMrk`/`LongitudeMrk`, else `Latitude`/`Longitude`, of the survey's `*_survey_area_data.csv`, with EXIF for photos the table lacks), its source (`rtk_fixed`, `rtk_float` or `gnss`), the height (`RelativeAltitude` plus the flight's offset), heading and gimbal angles, the image mode (`uncorrected` for DewarpFlag 0, `corrected` for 1) and the camera calibration used. `--height-offsets` is a CSV with header `flight,offset_m,method`; it may list other and sealed flights (sealed rows are never read). A flight with no offset gets no pose rows: the command says so and exits 2. Calibration comes from `calibration_uncorrected.json` / `calibration_corrected.json` in the survey folder, or `--calibration-uncorrected` / `--calibration-corrected`: JSON with keys `schema` (`symsorter.camera_calibration/1`), `image_mode`, `width`, `height`, `fx`, `fy`, `cx`, `cy` (absolute pixels), `k1`, `k2`, `k3`, and optional `p1`, `p2` which must be 0. With no file the photo's own `DewarpData` is used (tangential terms dropped; `k` set to 0 for corrected photos); a corrected photo without it falls back to the `Calibrated*` tags, an uncorrected one gets no row. If photos are in a mode for which only the other mode's calibration was supplied, the run is refused and nothing is written. A rerun with nothing changed writes nothing (the same calibration file given by another path counts as unchanged); a changed offset or calibration adds a new row per changed photo at a higher `pose_version`. If a photo that has a pose would get none in this run (for example a calibration of the wrong picture size, or inputs gone), the run is refused (`N photos that have a pose would lose it; fix the inputs or pass --retire`) and writes nothing; with `--retire` such a photo gets a retire row (`image`, `pose_version`, `retired: true`, `reason`) and has no pose until a later run can pose it again. `--dry-run` reports what a run would do, including that refusal. A flight with no offset row when some rows of the offsets file have a flight name that cannot be read says how many. `--height-offsets` and calibration files may not lie inside a sealed folder; the output is counts only:

```bash
symsorter marks-pose --survey /data/ZZZB_20200101T0900 --sealed sealed_surveys.txt \
  --height-offsets /data/height_offsets.csv
```

Positions: `marks-locate` projects each current entry's pixel (a point, or the centre of its box or polygon's bounding box) onto a flat plane `height_m` below the camera of its photo's latest pose in `marks_pose.jsonl` (method `flat_plane_gc/1`: tilt is 90 degrees plus the gimbal pitch, gimbal roll is not used, heading is the gimbal yaw; at heading 0 the top of the picture is north and its right is east). The heading is taken as a true-north bearing (an assumption still to be confirmed on real photos) and turned into a UTM grid bearing by subtracting the meridian convergence at the photo, atan(tan(lon - lon0) * sin(lat)) with lon0 the zone's central meridian. Each result is appended as a new register row of source kind `position` (`by: marks-locate`) that repeats the entry's label and carries `position` with exactly the keys `easting`, `northing`, `crs`, `pose_version` and `method`. Position rows are not judgments: any outside reader of the register must skip rows with `source.kind == "position"` when counting judgments. Positions are provisional and derived: position rows never change an entry's label, view, certainty, conflict, settled state or shape, never bring back a retracted entry, and never count as a review. A position is recomputed, as a new row, when the photo's `pose_version` changes, or when the mark's pixel (point, or box/polygon centre) has changed since the position was computed (counted as `moved`; a new shape with the same centre does not move it); when a photo's pose is retired, or its new pose cannot place the pixel, the position is withdrawn by a row whose `position` is `{"withdrawn": true, "pose_version": N}`. A ray at or near the horizon (meeting the plane more than 20 heights away, about 87 degrees from nadir) is counted as `not_projectable` and gets no position; any other failure stops the command with one line and appends nothing. Positions are never printed: the command prints only `located`, `moved`, `appended`, `up_to_date`, `no_pose`, `not_projectable` and `withdrawn`. It reads only the pose table and the register; it opens no picture or calibration file, and the `Easting`/`Northing` columns of the survey table are never read. With no pose table it fails with `no pose table for this survey; run marks-pose first`; `--dry-run` appends nothing:

```bash
symsorter marks-locate --survey /data/ZZZB_20200101T0900 --sealed sealed_surveys.txt
```

Known limits: the survey name is taken from the folder path as given, so a symlink with an open name pointing at a sealed folder is not caught. Import order is survey marks first, then sorted thumbnails.

## Review session (view-once)

Label a flight's detector candidates in one pass over every class we study (e.g. `turtle_deep`, `turtle_surface`, `waves`), seeing each animal once: candidates that are the same object in consecutive photos form a group, and each group is one tile. The grid's top-left cell shows the active reference from the golden libraries; a click on it opens every class's references. Work is split across two machines.

**On deepthinker** (builds the data, run from a folder outside the repos):

```bash
# 1. Golden library: shortlist train-side thumbs, then pick in the normal grid, then finalise
symsorter review-golden-shortlist --thumb-roi thumb_roi.csv --survey-root ROOT --out ~/proj/review/golden/turtle/shortlist_v1
#    laptop: open shortlist_v1/grid.npz in the SymSorter grid, load classes.yaml, press 1 on the picks, save classifications.json
symsorter review-golden-finalise ~/proj/review/golden/turtle/shortlist_v1 --out-root ~/proj/review/golden   # writes golden/turtle/v<N>
# 2. Candidates and embeddings for one flight
symsorter review-build dets.jsonl --flight FLIGHT --survey-id AU/SITE/FLIGHT --survey-root ROOT --out ~/proj/review/FLIGHT
```

`review-build` finds each frame in `dets.jsonl` by its stem under the `--survey-root` folders (repeatable), only in folders named for the flight: `ROOT/FLIGHT/images/`, `ROOT/FLIGHT/`, `ROOT/<country>/<site>/FLIGHT/`, or `ROOT/` itself when ROOT is the flight folder. It never searches a survey root recursively. An absolute frame path is used only if it exists in a folder named `FLIGHT`. Every frame is found before anything is archived or encoded; if any are missing it stops and lists the first few stems. It refuses a flight or `--survey-id` on the sealed list.

**On the laptop** (runs the GUI): `scripts/review-sync pull`, then in `symsorter-gui` choose File > **Open Review Session...** and pick the flight folder. There is one window per flight, for all classes: the session loads the newest version of every `<flight>/../golden/<class>/v<N>/` (a flight already started reopens on the versions its log started with; a class added since is ignored for that flight). The first open asks for survey roots and a reviewer name (`review.local.json` beside the flight folders, laptop only). Decisions are appended to `<flight>/decisions.jsonl` on every screen; `<flight>/summary.json` is written beside it when the flight finishes. Then `scripts/review-sync push`. The v1 per-class logs (`<flight>/<class>/decisions.jsonl`) are not read by this session; move those `<class>/` folders aside (a v1 row in a log is refused with that advice).

**References.** The grid's top-left cell is the **reference cell** (amber outline): it shows the active reference's picture (or the seed shown in its place, see below), its class and sort on top, and below the **label** clicks will stamp (the manifest item's `label`, else the class). It is never a candidate: clicks, `Shift`-ranges, `U`, `Delete` and ✕ skip it, and the other `rows × cols − 1` cells hold the candidate tiles. Click the cell to open the reference popup: one row per golden class (`turtle` first) with every reference thumb of the class, then the class's seed if one is showing, then the class's sort switch **high / low / look**. Click a thumb to make that reference active (the popup closes); click a seed to make its class active at its current reference, seed kept. `Esc` or a click outside closes the popup. If the screen on view has no marks yet (no stamp, unsure or ✕), a change of reference or sort re-ranks it at once; once anything is marked the screen stays and the change ranks the **next** screen after Enter. The first `turtle` reference is active when a session opens. A reference may have a detector-score range (`score_range: [lo, hi]` or `"auto"`; none unless the manifest sets one); while it is active only groups whose score is inside the range come up. If none are left the window says "Nothing left for <label> in its score range: click another reference." After a screen with stamps, the seed the session added for a label takes its class's place, captioned "seed · <label>" with the label clicks will stamp; picking another reference of that class drops the seed. Z puts references, seeds and sorts back as they were when the undone screen was shown.

**Sort.** Each golden class ranks its screens one of three ways, set in the popup for every reference of the class for the rest of the session: **high** (detector score high first, blended with similarity to the active reference and its label's seeds), **low** (score low first, same blend), **look** (similarity alone, groups with and without a detector score together). With high and low, groups without a score come last. Each screen's row in `decisions.jsonl` records the sort that ranked it (`"sort"`), and resuming restores it.

A golden `manifest.json` may set `"score_weight"` (0–1, default 0.8): how much high and low lean on the detector score versus similarity. It may also set `"sort"`: `"high"`, `"low"` or `"look"` (anything else is refused). Without it: `score_weight` 0 means `look`, the `turtle` class `high`, any other class `look`.

Keys and clicks:

| Action | How |
|---|---|
| stamp a tile with the brush (again: clear; stamped with another label or reject: restamp) | click |
| stamp a range of tiles (reading order, from the last clicked) | `Shift`-click |
| stamp the other animal while held (release: back) | hold `X` |
| mark reject while held (clicks, `Shift`-ranges, `A`); sort unchanged | hold `C` |
| paint unmarked tiles: drag across them after a click (they get what the click put on its tile; already marked tiles are skipped; a click that cleared its tile paints nothing) | click and drag (hold `C`: reject) |
| fill every unmarked tile with the brush | `A` |
| look at the whole group; mark single sightings ✕ "reject this sighting only" | right-click (two-finger click on a Mac) opens the group in photo order; click a sighting to toggle ✕; `Esc` or a click outside closes it |
| mark the tile under the pointer unsure (again: clear) | `U` |
| clear every stamp, reject mark, unsure mark and ✕ on the screen | `Delete` (`delete`/Backspace on a Mac) |
| commit the screen (only when every tile is marked; it also commits by itself 1 s after the last tile is marked) | `Enter`, or double-click anywhere on the grid (the double-click's first click does not stamp) |
| undo the last screen | `Z` |
| show the detection box (yellow) and other candidates in the tile (dashed cyan) | hold `Space` |
| centre zoom of the tiles (full context, 192, 128, 64 px) | `+` / `-` (or `Shift+Ctrl+=` / `Shift+Ctrl+-`) |
| look closer | hover; the wheel over a tile sets how close (192 down to 32 px, remembered; display only, not logged) |

**Brush.** Like the two colour swatches in Paint, the window has a **brush** and a **previous brush**: the last two animal labels used, each remembered with the reference it came with. The reference cell shows what a click stamps in its bottom band (red for reject) and the other swatch above it. Picking an animal reference sets the brush to its label; the old brush becomes previous. **Hold `X`** and clicks stamp the previous animal (e.g. turtle_deep while the brush is turtle_surface); let go and they stamp the brush again. Holding `X` never changes the brushes, the active reference or the sort, and letting go of the window (focus out) ends the hold. Reject is never one of the two: **hold `C`** (next to `X`) and clicks, `Shift`-click ranges and `A` mark reject; let go and clicks stamp the animal again. Holding `C` never changes the sort. A brush change never relabels tiles already stamped. The brushes are not logged; a session opens (or resumes) with the active reference's brush and no previous brush.

**Hunting rejects.** `reject` is a reserved golden class (`golden/reject/v<N>/`, every item labelled `reject`; the label `reject` anywhere else, or any other label in it, is refused). Only animals are classes of their own; waves, benthic, ocean, beach and boats are all reject thumbs, so you never say what kind of reject a tile is. Pick a reject thumb in the popup to rank the flight by "looks like a reject": while it is active every click marks reject and `A` fills the screen with reject. Holding `X` stamps the other animal of the brush pair while it is down; let go and clicks mark reject again. A reject-marked tile is logged exactly as an unstamped one (its group rejected). When the session has reject references, each screen also adds a **reject seed** (logged in `seeds_added` under `reject`): of the tiles whose group was rejected outright, the one least like the reject references and earlier reject seeds, as for stamped labels. Logs started without a `reject` class get no reject seeds.

**How each tile was decided** is logged per screen in the optional field `how` (shown id → `click`, `range`, `drag`, `fill` or `key` for `U`), for every stamped, reject-marked or unsure tile; replay ignores it. It lets you check later whether tiles filled with `A` or painted by a drag hide more misses than clicked ones.

**Every tile must be marked** (stamped with any label, marked reject, or unsure) before a screen leaves. `Enter` or double-click on a screen with unmarked tiles does nothing except flash those tiles red and say "N tiles not marked". Once the last tile is marked the screen commits by itself after 1 second (while the mouse button is down after a click, it waits until you let go); any change in that second restarts the wait (or cancels it if a tile is unmarked again), and `Z` undoes an automatic commit as usual. A reject-marked tile (red ✕ and red frame) is logged exactly as an unstamped tile: its whole group is rejected.

**Enter** commits: a stamped tile labels its whole group (the other sightings are recorded as carried), every unstamped tile rejects its whole group, an unsure tile marks its group unsure, and a ✕ rejects only that sighting (the rest of the group comes back later with its next-best sighting). A stamp and an unsure mark never sit on one tile: `U` on a stamped tile replaces the stamp, a click on an unsure tile stamps it, and a ✕ on the tile's own sighting clears both. A stamped tile shows a blue veil and its label in white capitals; under the pointer it shows plain. A tile whose group has a ✕ shows a small red ✕ badge (top right). A tile whose group has more than one sighting shows an amber ×N badge (N = all its sightings) at the bottom left; it stays visible under the pointer. The header shows the screen, the groups left and the turtle groups so far (groups stamped with a label of a `turtle` reference).

`Enter` and double-click do nothing while any tile on the screen still shows "loading…" or the screen is empty; tiles marked "frame not found" or "frame unreadable" can be decided. If a screen cannot be saved (e.g. disk full) the window says so and keeps the screen.

The screen grid (reference cell included) is fixed when the first screen is decided (tiles at least 160 px); until then it follows the window size, so maximising before the first key takes effect. Resuming on a smaller display is allowed while tiles stay at least 120 px; below that the window waits (and grows if it can) until the grid fits. A candidate set or golden library that changed since the log started is refused.

Sync (run on the laptop; each file has one writer):

```bash
scripts/review-sync pull   # candidates.json, embeddings.npz, golden/** (manifest, embeddings, thumbs, shortlist.json, classes.yaml, grid.npz)
scripts/review-sync push   # <flight>/decisions.jsonl, <flight>/summary.json, golden/*/shortlist_v*/classifications.json
scripts/review-sync both
```

Several flight folders on the laptop: give the folder, e.g. `scripts/review-sync push ~/review_hybrid`; the deepthinker side is then `proj/review_hybrid` (unless `REVIEW_REMOTE` is set in the environment). Every run prints which folders it syncs.

Settings stick with `scripts/review-sync config REVIEW_HOST=deep` (written to `~/.config/review-sync.conf`, or `REVIEW_SYNC_CONF`; `scripts/review-sync config` shows them). Environment variables still win over the file.

Settings: `REVIEW_HOST` (default `deepthinker`; empty means a local path, then `REVIEW_REMOTE` must be absolute), `REVIEW_REMOTE` (default `proj/review`), `REVIEW_DIR` (default `~/review`), `REVIEW_PYTHON` (default `python3`; must be able to import `symsorter`, used by the push check). `_work/` and `old_v*/` never sync. Keep the golden library under `golden/` in that folder so it syncs with the flights.

Pull keeps a `*.prev` copy of any pulled file it replaces (candidates, embeddings, manifest, `grid.npz`, thumbs too). Push first checks every `<flight>/decisions.jsonl` against its flight's `candidates.json` and aborts, listing the files, if a log was written for different candidates.

**Rebuilding a flight** (`review-build --new-version` on deepthinker archives the reviewed output to `old_v<N>`). Finish with the laptop first: `scripts/review-sync push` the old decisions, rebuild, then on the laptop move `<flight>/decisions.jsonl` and `<flight>/summary.json` into `<flight>/old_v<N>/` (the same `N` deepthinker used) and only then `scripts/review-sync pull`. Pulling before that leaves the old log beside the new candidates, and push will refuse it.

## Dropcam (best frame per burst, per station)

For drop-camera folders. A **burst** is the frames sharing a group number in the filename (regex,
default `_(\d{4})_D_\d+\.JPG$`: `0162` in `DJI_…_0162_D_001.JPG`). A **station** starts at a
clipboard burst and takes the bursts after it until the next clipboard burst: clipboard, sample 1,
sample 2, sample 3 … You pick one frame from each burst: the best clipboard frame, and the best
frame of each sample.

1. Encode the folder and sort every frame in the main window (e.g. with `dropcam_classes.yaml`:
   1 clipboard, 2 bottom, 3 boat, 4 water). Use the **Unallocated** filter so sorted frames drop
   out. Save (`classifications.json`).
2. File › Open Dropcam Folder… (or `symsorter-gui --dropcam DIR`). On first open choose the regex,
   the clipboard class and which classes can be picked (default: all; untick e.g. boat, water —
   a burst with no frames of a picked class is skipped).
3. One station at a time, one row per burst (e.g. "0163 bottom · sample 1"; "mixed" if it holds
   more than one class). Click / Enter picks the best frame of its burst (the cursor then moves to
   the next burst still to pick); X knocks out a frame, Shift+X a whole burst (the last frame left
   in a burst becomes its pick); U undoes; 0 = none usable in this burst; arrows move; N/P
   next/previous station; "Next unfinished"; hold Space for a big preview; Z zooms; R reloads.
   The dashed frame is the sharpest in a burst — a suggestion, not saved until you pick.
4. Export… (or `symsorter dropcam-export DIR [--copy]`) writes `dropcam_picks.csv` — one row per
   burst: `station_index, clipboard_burst, burst, role, status, class, file, sharpness,
   capture_time` (status: picked / none_usable / missing / nothing_to_pick) — and optionally
   `best_frames/S03_0167_sample1__<frame>`.

Files written next to the images: `dropcam_picks.json` (picks, saved on every change),
`dropcam_sharpness.json` (cache). `classifications.json` is only read. Picks follow their frame if
you re-sort.

## GUI Controls

Common shortcuts:

- `Ctrl+O`: Load embeddings NPZ
- `Ctrl+Shift+O`: Load class file
- `Ctrl+S`: Save classifications (in outline viewer: save polygons)
- `Ctrl+E`: Export YOLO annotations
- `Ctrl+J`: Export classifications JSON
- `Ctrl+Shift+J`: Import classifications JSON
- `R`: Reset order
- `L`: Toggle classification labels (in outline viewer: lasso tool)
- `Shift+C`: Sort by class
- `Ctrl+Shift+C`: Show classified images
- `Ctrl+=` / `Ctrl+-`: Thumbnail size
- `Shift+Ctrl+=` / `Shift+Ctrl+-`: Crop zoom
- Double-click image: sort by visual similarity
- `O`: Outline viewer (see [Outline mode](#outline-mode-turtle-polygons))
- `Shift+F`: Original-frame panel in the Outline viewer (File → Set Survey Roots…)
- `Shift+O`: Toggle outline overlays (crop-aware; locked polys draw green)
- `Shift+W`: Sort by outline needs-work (unlocked/empty first, locked last)
- `P` / `B` / `D`: In-grid SAM point / box / delete (multi-turtle; Del = last; Shift+Del = clear)
- `Shift+P`: Turn outline prompt mode off

Class assignment shortcuts come from your class file `keystroke` values.

## Class File Formats

YAML:

```yaml
classes:
  - name: turtle
    class_id: 7
    keystroke: "5"
    description: "Sea turtle"
  - name: sand
    keystroke: "s"
```

Text formats are also supported:

```text
turtle:5
sand:s
```

or one class per line:

```text
turtle
sand
```

## Output Files

- Embeddings: `encoding_<model_type>_<crop>.npz` in each processed folder
- Classification state: `classifications.json` (COCO-style) beside NPZ
- Prepared dataset map: `symsorter_prepare_map.json` in prepared output folder
- YOLO export (GUI): `labels/*.txt` and `classes.txt`

## SymSorter apps: full and min

Two installable apps. **min** (the default) is SymSorter Review: dot review, adjudication, and review thumbs. **full** is SymSorter: the image browser, CLIP/DINO encode and sorting, outline slice review with SAM, review thumbs, and the blind tools.

Model weights are not bundled. CLIP and DINO download into the user cache on first use. SAM weights are unchanged: the app looks for `sam_b.pt` the same way it does in a checkout.

With no variant, `bash scripts/build_mac.sh` and `.\scripts\build_windows.ps1` build min. Pass `full` for SymSorter. `--print-plan` prints the variant, spec, and venv path, then exits. Each script makes a clean virtualenv (`build/venv` for min, `build/venv-full` for full), installs that variant's dependencies, installs this package with `--no-deps`, writes `symsorter/_build_info.py`, then runs PyInstaller. Linux and Windows full builds install torch and torchvision from the CPU wheel index (`https://download.pytorch.org/whl/cpu`) so the bundle has no CUDA libraries. The Mac full build uses the default wheels (MPS).

Mac (the architecture of the machine you run it on):

```bash
bash scripts/build_mac.sh
bash scripts/build_mac.sh full
```

Min produces `dist/SymSorter Review.app` and `dist/SymSorter-Review-<version>-<arch>.dmg`. Full produces `dist/SymSorter.app` and `dist/SymSorter-<version>-<arch>.dmg`.

Windows (PowerShell):

```powershell
.\scripts\build_windows.ps1
.\scripts\build_windows.ps1 -Variant full
```

Min produces `dist\SymSorter-Review-<version>-win64.zip`. If Inno Setup's `iscc` is on PATH, the min script also builds the installer from `packaging/symsorter_review.iss`. Full produces `dist\SymSorter-<version>-win64.zip`.

Linux, as a smoke test of the same specs:

```bash
bash scripts/build_linux_smoke.sh
bash scripts/build_linux_smoke.sh full
```

The builds are unsigned. On a Mac, first launch is right-click the app, then Open. On Windows, More info, then Run anyway.

## Development

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT. See [LICENSE](LICENSE).

## Support

- Issues: https://github.com/NickMortimer/symsorter/issues
- Email: nick.mortimer@csiro.au
