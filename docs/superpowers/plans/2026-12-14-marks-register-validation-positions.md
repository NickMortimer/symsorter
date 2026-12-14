# Marks Register (validation and positions) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A reviewer can re-judge every mark of an open survey in the sorting grid and have the answers appended to the register, and every mark with a corrected camera height gets a provisional ground position computed from a per-survey pose table.

**Architecture:** Two halves that do not depend on each other. Validation: `queue.py` cuts blind thumbnails and an id table, `importers/grid_label.py` reads the grid's saved labels back onto the same `entry_id`, and `state.py` derives `settled` when two registered reviewers agree. Positions: `utm.py` (new, pure Python), `pose_inputs.py` and `pose_table.py` build the append-only `marks_pose.jsonl`, and `locate.py` appends position rows using the existing `symsorter.review.pose.project`. All logic is in pure functions under `symsorter/marks/`; commands are thin typer wrappers; no widget code is touched.

**Tech Stack:** Python >= 3.9 (`from __future__ import annotations`; no `match`, no runtime `X | Y`), typer, pytest, Pillow, numpy, PyYAML. All are already dependencies. `pyproj` is NOT a dependency and is not installed: Task 4 builds the projection. `exiftool` (already used by `symsorter/blind/exifpose.py`) is the EXIF reader.

**Spec:** `docs/superpowers/specs/2026-12-14-marks-register-design.md`, above all the section "Added by Nick on 2026-12-14, during the build". Read it, then `docs/superpowers/plans/2026-12-14-marks-register-core.md` (plan 1) for the conventions this plan continues.

**Scope.** Plan 2 of the register. Tasks 1 to 3 are the validation half, Tasks 4 to 7 the position half; either half can be built, reviewed and shipped without the other. Task 8 runs both on LAKE.

## Global Constraints

- **Reversal of plan 1.** Plan 1's rule "No easting, northing, latitude or longitude is ever written" is withdrawn by Nick (spec, 2026-12-14). A register row may now carry an optional `position` object, and `marks_pose.jsonl` holds camera positions. Pixel position stays the primary record; `points` is never changed by a position.
- **Positions are never shown.** No command prints, logs, or puts in an error message any easting, northing, latitude, longitude or height of a photo or mark. Commands print counts only. Exception classes listed in `_SHOWN` (`symsorter/commands/marks.py`) have their message printed, so their messages name a file, line or key and never a value read from a data file.
- **Only corrected positions.** A position is computed fresh from the mark's pixel position and the pose table. `PointEasting`, `PointNorthing`, the easting and northing columns of `manual_yolo_otu_matches.csv` / `manual_otu_yolo_exclude.csv`, and any other stored mark position are never read.
- **Append-only.** `marks_register.jsonl` and `marks_pose.jsonl` are only appended. A better pose is a new row with a higher `pose_version`; a better position is a new register row. Nothing is rewritten, reordered or deleted.
- **Sealed surveys.** Every command calls `_load_seal(sealed, flight)` (which calls `Seal.refuse`) before touching the survey folder, and refuses `--out`, `--labels`, `--queue`, `--height-offsets` and calibration paths that lie inside a sealed folder with `_in_sealed_folder`. There is no override flag. Rows of a mixed table: read the flight (or image stem) first and drop sealed rows before reading any other field (`open_rows`, `Seal.is_sealed_stem`).
- **Made-up data only.** Implementers build and test on synthetic files under `tmp_path`: flight `ZZZA_20200101T0900` sealed, `ZZZB_20200101T0900` open, stems like `DJIP4_RGB_AU_ZZZB_20200101T093015_0042`. Implementers never read, list or search anything under `/mnt/raid` or `~/proj`. Tasks 5 and 8 are marked **probe on LAKE**: the controller runs them, not a subagent.
- **Commands.** Every new command is wrapped in `_guarded(name)`; any failure is one plain stderr line and exit code 1, never a traceback. Own messages are raised as `CommandError`.
- **Schema strings.** Register stays `symsorter.marks_register/1` (the `position` key is optional and additive). New: `symsorter.marks_pose/1`, `symsorter.marks_queue/1`, `symsorter.camera_calibration/1`.
- **`by`.** A reviewer id matches `symsorter.blind.reviewers.ID_RE` (`R-XXXX`). `observer` is never accepted as `--reviewer`. Position rows are `by: "marks-locate"`.
- **No GUI logic.** Agents cannot see the GUI. Nothing in `symsorter/ui/`, `symsorter/core/` or `image_browser.py` changes. `classifications.json`, the grid npz and the classes file keep their formats (no board NOTE is needed for them).
- **Tests.** Run from the worktree root: `QT_QPA_PLATFORM=offscreen /home/mor582/code/symsorter/.venv/bin/python -m pytest symsorter/tests -q`. Baseline at the start of this plan: 1296 passed, 1 skipped. Tests never run `exiftool` or load a model: both are injected.
- Commit after each task. Do not push until Task 8.

## Review Focus

1. `marks-queue` pointed at an `--out` folder that already holds a queue (the reviewer may have unsaved or saved labels there): refused, nothing overwritten. Test in Task 2.
2. A labels file saved under a different reviewer identity than `--reviewer` (the laptop's stored reviewer, or someone else's file): refused, nothing appended. Test in Task 3.
3. An entry retracted, or re-labelled by someone else, between building the queue and importing the answers: a retracted entry is skipped and counted; any other answer still lands on the same `entry_id`. Test in Task 3.
4. A height-offsets file that lists the flight twice, or with an offset that is not a number: refused with one line, no pose rows. Test in Task 6.
5. A mark on a photo taken with the camera near the horizon (transit or turn photos): counted as `not_projectable`, no row, no crash, no coordinate in the output. Test in Task 7.

## File Structure

| File | Responsibility |
|---|---|
| `symsorter/marks/state.py` (modify) | derived `settled`; latest `position`; position rows carry no call |
| `symsorter/marks/schema.py` (modify) | optional `position` on a row, its validation |
| `symsorter/marks/matching.py` (modify) | public `centre_of` |
| `symsorter/marks/labels.py`, `label_map.yaml` (modify) | `turtle_just_below`, `not_of_interest` source labels |
| `symsorter/marks/queue.py` | which entries a reviewer still has to judge; thumbnails, grid npz, classes file, id table |
| `symsorter/marks/importers/grid_label.py` | the grid's saved labels + id table → rows |
| `symsorter/marks/utm.py` | WGS84 latitude/longitude → UTM easting/northing |
| `symsorter/marks/pose_inputs.py` | read the survey metadata table, EXIF, the offsets file, calibration files |
| `symsorter/marks/pose_table.py` | `marks_pose.jsonl`: build rows, read, append, latest per photo |
| `symsorter/marks/locate.py` | pose row + pixel → position row |
| `symsorter/commands/marks_queue.py` | `marks-queue` |
| `symsorter/commands/marks_pose.py` | `marks-pose`, `marks-locate` |
| `symsorter/commands/marks.py` (modify) | `marks-import --source grid_label`; new error types in `_SHOWN` |
| `symsorter/blind/exifpose.py` (modify) | `read_exif` takes the tag list as a parameter |
| `symsorter/cli.py` (modify) | register the three new commands and the new `marks-import` options |
| `symsorter/tests/test_marks_*.py` | one test file per new module; additions to the existing ones |

**What already exists and is reused, not rewritten:**

- Pixel to ground: `symsorter.review.pose.Pose(stem, easting, northing, h, yaw, tilt, roll, fx, fy, cx, cy, k1, k2, k3, time)` and `project(p: Pose, u: float, v: float) -> tuple[float, float]` (flat plane `h` metres below the camera; raises `ValueError` for a ray at or above the horizon). Its CSV format (`read_pose_csv`: columns `image, easting, northing, h, yaw, tilt, roll, fx, fy, cx, cy, time`, optional `k1..k3`) is what the review tool takes; this plan does not write that CSV.
- Metadata table: `symsorter.blind.exifpose.survey_csv(folder: Path) -> Optional[Path]` finds the folder's single `*_survey_area_data.csv`. Existing code (`_csv_rows`) takes the image name from column `NewName`, else `FileDest`, and the position from `LatitudeMrk` / `LongitudeMrk` (the plain `Latitude` / `Longitude` columns are rebuilt from rounded DMS text). `parse_dewarp(value) -> Optional[tuple[fx, fy, cx_offset, cy_offset, k1, k2, k3]]` parses `DewarpData`. `read_exif(paths) -> list[dict]` runs `exiftool -n -json`. The convention `tilt = 90 + GimbalPitchDegree`, `roll = 0`, `yaw = GimbalYawDegree`, `cx = W/2 + cx_offset`, `cy = H/2 + cy_offset`, and "DewarpFlag 1 means k1 = k2 = k3 = 0" comes from `poses_from_exif`.
- No code in the repo converts latitude/longitude to a named coordinate system (`exifpose.LocalFrame` is local metres about an arbitrary origin). Task 4 builds it.
- Thumbnails: `symsorter.outline.review_folder.CROP_SIZE` (224) and its JPEG settings (`format="JPEG", quality=95`). `crop_origin` there clamps the window inside the frame, so a mark near an edge is not centred; the queue does not use it.
- What the sorting grid opens: a folder of images plus a grid npz written by `symsorter.clip_encode.save_folder_embeddings(npz_path, embeddings_dict, dimensions_dict, crop_size, model_type)` (keys are file names relative to the npz's folder; the grid shows them in the dict's order). `symsorter/review/export_thumbs.py` is the model: npz named `encoding_dinov3_000.npz`, `crop_size=0`, `model_type="dinov3"`. Vectors come from an `symsorter.review.encode.Encoder` (`name: str`; `__call__(images: list[Image]) -> np.ndarray`, n x D float32); the real one is `DinoEncoder()`.
- Classes file: YAML `classes: [{name: ..., class_id: ...}]` (`symsorter/core/class_manager.py`). The first nine classes get the number keys 1 to 9 by position.
- Saved labels: `classifications.json` beside the npz, COCO-style (`symsorter/io/classifications.py`): `categories[{id, name, removed?}]`, `images[{id, file_name, hidden}]`, `annotations[{image_id, category_id, category_name, time?}]`, and top-level `reviewer: {id, name}`. The grid takes the reviewer from the nearest `review.json` (`{"reviewer_id": ...}`) in the folder or up to three parents (`symsorter.reviewer.resolve_reviewer`), else from the laptop's settings.
- Sealed list: `symsorter.outline.survey_lists.read_id_list(path) -> frozenset[str]`, always through `symsorter.marks.sealed.Seal`.

---

### Task 1: `settled` when two registered reviewers agree

**Files:**
- Modify: `symsorter/marks/state.py`
- Test: `symsorter/tests/test_marks_state.py`

**Interfaces:**
- Consumes: `symsorter.blind.reviewers.ID_RE`
- Produces: `current_entries(rows) -> list[Entry]` unchanged in signature. `Entry.certainty` may now read `"settled"` with no `settled` row in the file. `Entry.by` is then the id of the latest agreeing reviewer.

**Decisions:**
- This is derived state. No row is written or edited to make an entry settled.
- Take the existing `latest_by` (the latest rank-2 row per `by`, after the last retraction). When no `settled` row exists and there is no conflict: if at least two rows in `latest_by` have a `by` matching `ID_RE`, `certainty == "checked"`, and the same `(label, view, false_positive)`, the entry reads `certainty: "settled"`, and its call (`label`, `view`, `false_positive`, `by`, `source_label`) comes from the latest of those agreeing rows.
- `observer` never counts towards agreement (spec: an observer mark plus one reviewer is `checked`). An `unsure` row never counts.
- Conflict is unchanged and wins: any two rows in `latest_by` that differ in `label` or `false_positive` make the entry `unsure` with `conflict: True`, whoever else agrees.
- Two reviewers with the same label but different `view` are neither a conflict nor settled: the entry stays `checked`.

- [ ] **Step 1: Write the failing tests** in `test_marks_state.py` with the existing `_row` helper:
  - `test_two_registered_reviewers_agreeing_is_settled`: `checked` rows by `R-AAAA` and `R-BBBB`, both `turtle`/`deep` → `certainty == "settled"`, `conflict is False`, `by == "R-BBBB"` (the later one).
  - `test_observer_plus_one_reviewer_is_checked`: `checked` by `observer` and `checked` by `R-AAAA`, same call → `certainty == "checked"`.
  - `test_same_reviewer_twice_is_not_settled`: two `checked` rows by `R-AAAA` → `"checked"`.
  - `test_same_label_different_view_is_checked_not_settled`: `R-AAAA` `turtle`/`surface`, `R-BBBB` `turtle`/`deep` → `"checked"`, `conflict is False`.
  - `test_a_third_reviewer_disagreeing_is_a_conflict`: two agree on `turtle`, `R-CCCC` says `waves` with `false_positive=True` → `conflict is True`, `certainty == "unsure"`.
  - `test_unsure_row_does_not_count_towards_settled`: `R-AAAA` `checked`, `R-BBBB` `unsure` → not `"settled"`.
  - `test_derived_settled_does_not_depend_on_row_order`: `current_entries(rows) == current_entries(list(reversed(rows)))` for the first case.
  - (`R-AAAA` etc. match `ID_RE`; use ids built from its alphabet, e.g. `R-AAAA`, `R-BBBB`, `R-CCCC`.)
- [ ] **Step 2: Run to verify they fail.** `... -m pytest symsorter/tests/test_marks_state.py -q` → the new tests fail on `certainty`.
- [ ] **Step 3: Implement in `state._resolve`.**
- [ ] **Step 4: Run `test_marks_state.py`, then the whole suite.** Expected: all pass.
- [ ] **Step 5: Commit** (`feat(marks): settled when two registered reviewers agree`)

---

### Task 2: Validation queue and `marks-queue`

**Files:**
- Create: `symsorter/marks/queue.py`, `symsorter/commands/marks_queue.py`
- Modify: `symsorter/marks/matching.py` (public `centre_of`), `symsorter/marks/label_map.yaml`, `symsorter/commands/marks.py` (`QueueError` in `_SHOWN`), `symsorter/cli.py`, `README.md`
- Test: `symsorter/tests/test_marks_queue.py`, additions to `test_marks_labels.py`

**Interfaces:**
- Consumes: `state.current_entries`, `state.Entry`; `sealed.Seal`; `register.read_open_register`, `register_path`; `symsorter.outline.review_folder.CROP_SIZE`; `symsorter.outline.frames.IMAGE_EXTS`; `symsorter.clip_encode.save_folder_embeddings`; `symsorter.review.encode.Encoder`; from `commands/marks.py`: `_guarded`, `_load_seal`, `_require_valid`, `_in_sealed_folder`, `_is_inside`, `CommandError`.
- Produces:
  - `matching.centre_of(shape: str, points, bbox) -> tuple[float, float]`: rename of the existing `_centre` (keep `_centre` as an alias). Task 7 uses the same name; whichever task runs first makes the rename.
  - `queue.QUEUE_SCHEMA = "symsorter.marks_queue/1"`, `TABLE_NAME = "marks_queue.json"`, `NPZ_NAME = "encoding_dinov3_000.npz"`, `CLASSES_NAME = "classes.yaml"`, `REVIEW_NAME = "review.json"`
  - `queue.QUEUE_CLASSES = ("turtle_surface", "turtle_just_below", "turtle_deep", "unsure", "not_of_interest", "waves", "ocean", "benthic", "beach", "boat", "ray", "shark", "dugong", "dolphin", "human", "fish_school")`
  - `class QueueError(ValueError)`
  - `@dataclass class QueueReport`: `queued: int = 0, already_judged: int = 0, no_image: int = 0, unreadable_image: int = 0, not_this_survey: int = 0, wider_than_thumb: int = 0`
  - `entries_to_judge(rows: list[dict], reviewer: str) -> tuple[list[Entry], int]`: current entries with no row by `reviewer`, and the number already judged.
  - `thumb_rect(cx: float, cy: float) -> tuple[int, int, int, int]`
  - `build_queue(survey_dir: Path, flight: str, rows: list[dict], reviewer: str, out: Path, seal: Seal, encoder: Encoder, now: str, rng: random.Random) -> QueueReport`
  - `read_queue(folder: Path) -> dict` (the id table; raises `QueueError`)
  - CLI: `symsorter marks-queue --survey DIR --sealed FILE --reviewer ID --out DIR [--seed INT]`

**Decisions:**
- "Judged by the reviewer" means the entry has at least one non-retracted row, after its last retraction, whose `by` equals the reviewer id, of any source kind. An `unsure` answer counts as judged and is not queued again.
- Every current entry is queued, whatever its label, certainty or source: turtles, other animals and false positives alike.
- The thumbnail is 224 x 224 px at native resolution, **always centred** on `centre_of(entry.shape, entry.points, entry.bbox)`: `thumb_rect` is `(l, t, l + 224, t + 224)` with `l = round(cx - 112)`, `t = round(cy - 112)`. The picture is opened with Pillow, converted to RGB and cropped with that rectangle, so anything beyond the frame edge is black. Saved as JPEG, quality 95. Nothing is drawn on the pixels. An entry whose `bbox` is wider or taller than 224 px is still cut, and counted in `wider_than_thumb`.
- The original picture is found by one scan of `survey_dir` (not recursive) for files whose suffix is in `IMAGE_EXTS` and whose name does not start with `._`, indexed by case-folded stem. A stem is checked with `seal.is_sealed_stem` and against the flight's site and day before the file is opened; failures count in `not_this_survey`. No file → `no_image`; Pillow cannot open it → `unreadable_image`. The queue continues.
- File names are `q_<10 hex>.jpg` from `rng.getrandbits(40)`, redrawn on a collision. The order of thumbnails in the npz and in the id table is `rng.shuffle` of the entries. The command builds `rng = random.Random(seed)` when `--seed` is given, else `random.Random(secrets.randbits(64))`.
- `--out` gets exactly: the thumbnails; `encoding_dinov3_000.npz` written with `save_folder_embeddings(out / NPZ_NAME, {name: vector}, {name: (224, 224)}, crop_size=0, model_type="dinov3")`, vectors from `encoder(images)` called on chunks of 512 thumbnails; `classes.yaml` with `QUEUE_CLASSES` in order, `class_id` = position + 1, no `keystroke`; `review.json` `{"reviewer_id": "<id>"}` so the grid stamps the saved labels with this reviewer; and `marks_queue.json`:
  `{"schema": QUEUE_SCHEMA, "survey": flight, "reviewer": id, "created": now, "items": [{"file": "q_….jpg", "entry_id": "e-…", "image": "<stem>", "crop_left_top": [l, t]}]}`. The id table holds no label, view, certainty, source or `by`.
- `marks_queue.json` is written last, with a temp file and `os.replace`. With nothing to queue, `--out` is not created and the command prints `queued: 0`.
- The command refuses, before opening the survey: a `--reviewer` that does not match `ID_RE` (`CommandError("--reviewer must be a registered reviewer id (R-XXXX)")`); `--out` inside `--survey` or inside a sealed folder; `--out` that exists and is not empty (`CommandError("--out already holds files; use a new folder")`).
- The command imports `DinoEncoder` from `symsorter.review.encode` inside the command function (so tests can replace it) and builds `DinoEncoder()` only after every check has passed and there is at least one entry to judge. It prints the `QueueReport` fields as `name: N` lines, then `open <out>/encoding_dinov3_000.npz in the grid and load <out>/classes.yaml`.
- `label_map.yaml` gains `turtle_just_below: {label: turtle, view: just_below, false_positive: false}` and `not_of_interest: {label: not_of_interest, view: null, false_positive: true}`, so every class in `QUEUE_CLASSES` except `unsure` maps with `map_label` (Task 3 relies on this).

- [ ] **Step 1: Write the failing tests** in `test_marks_queue.py`. Helpers: `_survey(tmp_path)` makes `tmp_path / "ZZZB_20200101T0900"` with a 600 x 400 RGB JPEG for stem `DJIP4_RGB_AU_ZZZB_20200101T093015_0042`; `FakeEncoder` has `name = "fake"` and returns `np.ones((len(images), 4), np.float32)`; rows are made with `schema.make_row`.
  - `test_thumb_rect_is_centred`: `thumb_rect(300, 200) == (188, 88, 412, 312)`; `thumb_rect(5, 5) == (-107, -107, 117, 117)`.
  - `test_entries_to_judge_skips_what_the_reviewer_has_judged`: two entries, one with a `checked` row by `R-AAAA` → `([the other], 1)`; for `R-BBBB` → both, 0.
  - `test_queue_writes_the_grid_layout`: two point entries → `--out` holds 2 `q_*.jpg` of size 224 x 224, `encoding_dinov3_000.npz` whose `filenames` equal the id table's `file` list in order, `classes.yaml` whose names equal `list(QUEUE_CLASSES)`, `review.json == {"reviewer_id": "R-AAAA"}`, and `marks_queue.json` with `schema`, `survey == "ZZZB_20200101T0900"`, `reviewer == "R-AAAA"` and two items whose `entry_id` set equals the register's.
  - `test_file_names_and_table_show_no_label_or_source`: entries labelled `turtle` (`sorted_thumb`, `checked`) and `waves` → no file name in `--out` and no value in `marks_queue.json` contains `turtle`, `waves`, `checked`, `original`, `sorted_thumb`, `survey_mark` or `observer`.
  - `test_order_is_shuffled_and_repeatable_with_a_seed`: 20 entries; `random.Random(1)` twice gives the same `entry_id` order; that order differs from sorted `(image, entry_id)` order.
  - `test_mark_at_the_frame_corner_is_centred_with_black_padding`: point at `(0, 0)` → thumbnail pixel `(10, 10)` is black, pixel `(112, 112)` equals the picture's pixel `(0, 0)` within JPEG tolerance (each channel within 12).
  - `test_missing_and_unreadable_pictures_are_counted`: one entry with no picture, one whose picture is a text file → `no_image == 1`, `unreadable_image == 1`, the third entry is queued.
  - `test_sealed_stem_is_never_opened`: an entry whose `image` is a `ZZZA` stem, with a file of that name present → `not_this_survey == 1`, no thumbnail for it.
  - `test_box_wider_than_the_thumb_is_cut_and_counted`: a 300 px box → queued, `wider_than_thumb == 1`.
  - CLI, with `monkeypatch.setattr("symsorter.review.encode.DinoEncoder", FakeEncoder)` and `typer.testing.CliRunner`:
    - `test_cli_queue_counts`: exit 0, output has `queued: 2` and `already_judged: 0`.
    - `test_cli_refuses_a_sealed_survey_before_opening_it`: `--survey` is a `ZZZA_20200101T0900` folder that does not exist → exit 1, output says sealed, not "not found".
    - `test_cli_refuses_observer_as_reviewer`: `--reviewer observer` → exit 1.
    - `test_cli_refuses_out_that_already_holds_a_queue` (Review Focus 1): run twice into the same `--out` → second exit 1, `marks_queue.json` bytes unchanged.
    - `test_cli_refuses_out_inside_the_survey`.
    - `test_cli_nothing_to_queue_creates_no_folder`: every entry already has a row by the reviewer → `queued: 0`, `--out` does not exist.
  - In `test_marks_labels.py`: `test_every_queue_class_but_unsure_maps`: `map_label(c) is not None` for each; `map_label("turtle_just_below") == ("turtle", "just_below", False)`; `map_label("not_of_interest") == ("not_of_interest", None, True)`.
- [ ] **Step 2: Run to verify they fail** (`No module named 'symsorter.marks.queue'`).
- [ ] **Step 3: Implement** `centre_of`, the two label-map lines, `queue.py`, `commands/marks_queue.py` (`marks_queue_command(survey, sealed, reviewer, out, seed)` under `@_guarded("queue")`), add `QueueError` to `_SHOWN`, and register `marks-queue` in `cli.py` beside `marks-match`.
- [ ] **Step 4: Run `test_marks_queue.py` and `test_marks_labels.py`, then the whole suite.**
- [ ] **Step 5: Add a "Validation queue" paragraph to the README "Marks register" section** (the command, what `--out` holds, that the reviewer opens the npz and loads `classes.yaml`). **Commit** (`feat(marks): validation queue of blind thumbnails`)

---

### Task 3: Read the grid's answers back (`marks-import --source grid_label`)

**Files:**
- Create: `symsorter/marks/importers/grid_label.py`
- Modify: `symsorter/commands/marks.py` (`marks_import_command`), `symsorter/cli.py` (options `--labels`, `--queue`, `--reviewer`), `README.md`
- Test: `symsorter/tests/test_marks_import_grid.py`, additions to `test_marks_commands.py`

**Interfaces:**
- Consumes: `queue.read_queue`, `queue.QUEUE_CLASSES`, `queue.QueueError` (Task 2); `labels.map_label`; `schema.make_row`; `state.current_entries`; `sealed.Seal`.
- Produces:
  - `SOURCE_KIND = "grid_label"`
  - `@dataclass class GridReport`: `built: int = 0, not_judged: int = 0, not_in_queue: int = 0, entry_gone: int = 0, unknown_class: dict = field(default_factory=dict)`
  - `read_grid_labels(path: Path) -> tuple[dict[str, tuple[str, Optional[str]]], Optional[str]]`: `{file_name: (class_name, time or None)}` and the file's `reviewer.id` (None when absent). Raises `QueueError("labels file is not a SymSorter classifications file")` on anything else.
  - `grid_label_rows(flight: str, labels: dict, table: dict, reviewer: str, existing_rows: list[dict], now: str, seal: Seal) -> tuple[list[dict], GridReport]`
  - CLI: `symsorter marks-import --source grid_label --survey DIR --sealed FILE --labels FILE --queue DIR --reviewer ID [--dry-run]`

**Decisions:**
- An annotation's class is its `category_name` when present and non-empty, else the name of its `category_id` among the file's categories that are not `removed` (the rule of `symsorter.core.folder_flow.label_from_annotation`). An annotation that resolves to no name is ignored. `hidden` is ignored. A thumbnail with no annotation is `not_judged`.
- One row per judged thumbnail, on the id table's `entry_id` (passed to `make_row(entry_id=...)`): `by` = reviewer, `source_kind` = `grid_label`, `source_ref` = `"<reviewer>/<entry_id>"`, `source_label` = the class name, `image`, `shape` and `points` copied from the entry's current state (so the best shape is unchanged).
- Class → call: for every class but `unsure`, `(label, view, false_positive) = map_label(class)` and `certainty = "checked"`. For `unsure`: `certainty = "unsure"` and `label`, `view`, `false_positive` are copied from the entry's current call.
- `time` is the annotation's `time` when it parses with `schema.parse_time`; otherwise `now` with `time_is_import=True`.
- A class not in `QUEUE_CLASSES` writes no row and counts in `unknown_class[name]`. A labelled file that is not in the id table counts in `not_in_queue`. An `entry_id` that is no longer a current entry (retracted since) counts in `entry_gone`. An item whose `image` fails `seal.is_sealed_stem` or is not of this flight's site and day is dropped without a count.
- The command refuses, with a `CommandError` and nothing appended: `--labels`, `--queue` or `--reviewer` missing for this source, or given for another source; `--reviewer` not matching `ID_RE`; the id table's `survey` differing from the flight (case-folded); the id table's `reviewer` differing from `--reviewer`; the labels file's `reviewer.id` present and differing from `--reviewer` (`"the labels were saved by a different reviewer; refused"`); `--labels` or `--queue` inside a sealed folder.
- `grid_label` has no import-order requirement. The existing order checks for the other two sources are unchanged.
- Output: `built`, `appended`, `not_judged`, `not_in_queue`, `entry_gone`, then `unknown_class <name>: N` lines; a non-empty `unknown_class` exits 2 (as unmapped labels do today). Running the same import twice appends nothing the second time (`append_rows` already skips an equal decision; a changed answer is a new row).

- [ ] **Step 1: Write the failing tests.** Helper `_coco(labels, reviewer_id=None, times=None)` builds a `classifications.json` dict with categories from `QUEUE_CLASSES` (ids 1..16), one image per file and one annotation per labelled file, with `category_name` set.
  - `test_checked_row_lands_on_the_same_entry`: entry `e-1` (observer `turtle`/`deep`, `original`), answer `turtle_surface` → one row with `entry_id == "e-1"`, `by == "R-AAAA"`, `certainty == "checked"`, `label == "turtle"`, `view == "surface"`, `source == {"kind": "grid_label", "ref": "R-AAAA/e-1"}`, `source_label == "turtle_surface"`; `current_entries` then reads `checked` / `surface`.
  - `test_false_positive_and_animal_classes`: `waves` → `label == "waves"`, `false_positive is True`; `dugong` → `false_positive is False`, `view is None`; `not_of_interest` → `false_positive is True`.
  - `test_unsure_keeps_the_current_call`: answer `unsure` on an observer `turtle`/`deep` entry → row `certainty == "unsure"`, `label == "turtle"`, `view == "deep"`.
  - `test_shape_is_copied_so_the_outline_survives`: entry whose best shape is a polygon → row `shape == "polygon"` with the same points.
  - `test_annotation_time_is_used`: `time` `"2026-12-15T02:03:04Z"` → row `time` equals it and has no `time_is_import`; without it → `time == now`, `time_is_import is True`.
  - `test_category_id_is_used_when_there_is_no_category_name`, and `test_removed_category_is_ignored`.
  - `test_unlabelled_unknown_and_foreign_files_are_counted`: → `not_judged == 1`, `unknown_class == {"mystery": 1}`, `not_in_queue == 1`, no rows for them.
  - `test_retracted_entry_is_skipped_and_counted` (Review Focus 3): a retraction row added after the queue was built → `entry_gone == 1`, no row.
  - `test_relabelled_entry_still_gets_the_answer` (Review Focus 3): another reviewer's `checked` row added since → the row is built on the same `entry_id`.
  - `test_two_reviewers_agreeing_through_the_importer_is_settled`: import `turtle_deep` as `R-AAAA`, then as `R-BBBB` → `current_entries` reads `settled`. `test_two_reviewers_disagreeing_is_a_conflict`: `turtle_deep` and `waves` → `conflict is True`, `certainty == "unsure"`. (These two need Task 1.)
  - In `test_marks_commands.py` (build the queue folder by hand: `marks_queue.json` plus a `classifications.json`; no encoder needed):
    - `test_grid_label_import_then_again_adds_nothing`: first run `appended: 2`, second `appended: 0`.
    - `test_grid_label_dry_run_writes_nothing`: register bytes unchanged.
    - `test_grid_label_refuses_labels_saved_by_another_reviewer` (Review Focus 2): labels `reviewer.id == "R-BBBB"`, `--reviewer R-AAAA` → exit 1, register bytes unchanged.
    - `test_grid_label_refuses_a_queue_made_for_another_reviewer_or_survey`.
    - `test_grid_label_unknown_class_exits_2_and_is_listed`.
    - `test_grid_label_refuses_a_sealed_survey_before_opening_it`.
    - `test_grid_label_options_are_refused_for_other_sources`: `--source survey_mark --labels x` → exit 1.
- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement** `grid_label.py`; extend `marks_import_command(source, survey, sealed, roi_csv, dry_run, no_survey_marks=False, labels=None, queue=None, reviewer=None)`; add the three options in `cli.py`.
- [ ] **Step 4: Run both test files, then the whole suite.**
- [ ] **Step 5: README**: add the `grid_label` example and one sentence each on `settled` (two registered reviewers with the same label and view) and on conflict. **Commit** (`feat(marks): import grid answers onto the same entry`)

---

### Task 4: Latitude/longitude to UTM (the piece the codebase lacks)

**Files:**
- Create: `symsorter/marks/utm.py`
- Test: `symsorter/tests/test_marks_utm.py`

**Interfaces:**
- Produces:
  - `utm_zone(lon: float) -> int` (1 to 60)
  - `utm_epsg(zone: int, south: bool) -> str` (`"EPSG:326NN"` north, `"EPSG:327NN"` south)
  - `to_utm(lat: float, lon: float, zone: Optional[int] = None) -> tuple[float, float, str]`: `(easting, northing, crs)`; `zone=None` uses `utm_zone(lon)`. Raises `ValueError("latitude or longitude out of range")` (no value in the message) for `|lat| > 84`, `|lon| > 180` or a non-finite input.

**Decisions:**
- WGS84 (`a = 6378137.0`, `f = 1/298.257223563`), scale `0.9996`, false easting `500000`, false northing `10000000` when `lat < 0`. Central meridian of zone `z` is `6z - 183` degrees.
- Algorithm: the Krüger series in the third flattening `n`, to order `n^4` (Karney 2011, "Transverse Mercator with an accuracy of a few nanometers", eq. 35 for the `alpha` coefficients). Standard library `math` only.

- [ ] **Step 1: Write the failing tests** (reference values checked against a second, independent series; tolerance 0.005 m):

```python
import math, pytest
from symsorter.marks.utm import to_utm, utm_zone, utm_epsg

@pytest.mark.parametrize("lat, lon, zone, e, n, crs", [
    (0.0, 126.0, 52, 166021.443, 0.000, "EPSG:32652"),
    (43.642567, -79.387139, 17, 630084.301, 4833438.586, "EPSG:32617"),
    (-33.8568, 151.2153, 56, 334900.570, 6252288.753, "EPSG:32756"),
    (-20.0, 118.5, 50, 656921.667, 7787816.036, "EPSG:32750"),
    (-8.5, 125.9, 51, 819307.464, 9059230.509, "EPSG:32751"),
])
def test_known_points(lat, lon, zone, e, n, crs):
    assert utm_zone(lon) == zone
    got_e, got_n, got_crs = to_utm(lat, lon)
    assert abs(got_e - e) < 0.005 and abs(got_n - n) < 0.005 and got_crs == crs

def test_central_meridian_is_500000():
    assert abs(to_utm(-20.0, 117.0)[0] - 500000.0) < 1e-6

def test_a_fixed_zone_is_honoured():
    assert to_utm(-20.0, 119.99, zone=50)[2] == "EPSG:32750"
    assert to_utm(-20.0, 120.01, zone=50)[2] == "EPSG:32750"

@pytest.mark.parametrize("lat, lon", [(85.0, 0.0), (0.0, 181.0), (float("nan"), 0.0)])
def test_out_of_range_is_refused_without_echoing_the_value(lat, lon):
    with pytest.raises(ValueError) as e:
        to_utm(lat, lon)
    assert not any(ch.isdigit() for ch in str(e.value))
```

- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement `utm.py`.**
- [ ] **Step 4: Run to verify they pass.**
- [ ] **Step 5: Commit** (`feat(marks): WGS84 to UTM without pyproj`)

---

### Task 5: Probe on LAKE (controller only): the metadata table

This task reads real data. The controller runs it on `LAKE_20230502T1441` only, after `Seal.refuse` confirms it is open. No subagent. Nothing is written to the survey folder. The findings file holds column names and counts, never a coordinate or a height.

**Files:**
- Create: `docs/superpowers/plans/2026-12-14-marks-register-pose-probe.md`

- [ ] **Step 1: The table.** `survey_csv(<LAKE folder>)` returns one file. Record its header. Confirm the image-name column is `NewName` (else `FileDest`), and that the stems of that column match the stems of the picture files in the folder: record matched, table-only and folder-only counts (2,316 photos expected).
- [ ] **Step 2: The columns.** Record which of these exist and how many rows have a non-empty value: `Latitude`, `Longitude`, `LatitudeMrk`, `LongitudeMrk`, `Easting`, `Northing`, `RelativeAltitude`, `AbsoluteAltitude`, `GimbalYawDegree`, `GimbalPitchDegree`, `GimbalRollDegree`, `FlightYawDegree`, `RtkFlag`, `DewarpFlag`, `DewarpData`, `CalibratedFocalLength`, `CalibratedOpticalCenterX`, `CalibratedOpticalCenterY`, `ImageWidth`, `ImageHeight`, `DateTimeOriginal`.
- [ ] **Step 3: The flags.** Value counts of `RtkFlag` (expected: 16 on all 2,316) and of `DewarpFlag`. How many `DewarpData` cells parse with `parse_dewarp`.
- [ ] **Step 4: One photo through exiftool.** For the first photo by name, `exiftool -n -json -RtkFlag -DewarpFlag -DewarpData -AbsoluteAltitude -GimbalRollDegree -FlightYawDegree -CalibratedFocalLength -CalibratedOpticalCenterX -CalibratedOpticalCenterY`: record which tags come back and whether `RtkFlag` and `DewarpFlag` equal that photo's table row (yes/no only).
- [ ] **Step 5: The projection.** With Task 4's `to_utm` on `LatitudeMrk`/`LongitudeMrk` (zone of the first photo): record the UTM zone's EPSG code, and the largest and median distance in metres between `to_utm(...)` and the table's `Easting`/`Northing`. Record also the largest distance between `to_utm` of the `Mrk` columns and of the plain `Latitude`/`Longitude` columns.
- [ ] **Step 6: The calibration.** Record how many rows have `|fx - CalibratedFocalLength| > 1` px, where `fx` is from `parse_dewarp`, and how many have an optical centre differing by more than 1 px from `W/2 + cx_offset`, `H/2 + cy_offset`.
- [ ] **Step 7: Commit the findings file. Decide.** If the image-name column is neither `NewName` nor `FileDest`, a column Task 6 marks required is absent under every name in its table, `DewarpFlag` has values other than 0 and 1, or `to_utm` and the table's `Easting`/`Northing` differ by more than 1 m: STOP and report to Nick. Otherwise list in the findings file any column whose name differs from Task 6's `TABLE_COLUMNS`, and go on; Task 6's implementer is given the findings file with their task.

---

### Task 6: Pose table and `marks-pose`

**Files:**
- Create: `symsorter/marks/pose_inputs.py`, `symsorter/marks/pose_table.py`, `symsorter/commands/marks_pose.py`
- Modify: `symsorter/blind/exifpose.py` (`read_exif(paths, tags=_EXIF_TAGS)`: the tag tuple becomes a parameter, default unchanged), `symsorter/commands/marks.py` (`PoseError` in `_SHOWN`), `symsorter/cli.py`, `README.md`
- Test: `symsorter/tests/test_marks_pose_inputs.py`, `symsorter/tests/test_marks_pose_table.py`, `symsorter/tests/test_marks_pose_command.py`

**Interfaces:**
- Consumes: `utm.to_utm`, `utm.utm_zone` (Task 4); `exifpose.survey_csv`, `parse_dewarp`, `read_exif`; `sealed.Seal`, `open_rows`, `site_day_of_stem`, `site_day_of_flight`; the Task 5 findings file.
- Produces, in `pose_inputs.py`:
  - `class PoseError(ValueError)`; `class CalibrationError(PoseError)`
  - `PHOTO_TAGS = ("GPSLatitude", "GPSLongitude", "RelativeAltitude", "AbsoluteAltitude", "GimbalYawDegree", "GimbalPitchDegree", "GimbalRollDegree", "FlightYawDegree", "RtkFlag", "DewarpFlag", "DewarpData", "CalibratedFocalLength", "CalibratedOpticalCenterX", "CalibratedOpticalCenterY", "ImageWidth", "ImageHeight", "DateTimeOriginal")`
  - `TABLE_COLUMNS: dict[str, tuple[str, ...]]`: tag → table column names in order of preference. `GPSLatitude: ("LatitudeMrk", "Latitude")`, `GPSLongitude: ("LongitudeMrk", "Longitude")`, every other tag → `(<the same name>,)`. Task 5's findings may add names here and nothing else.
  - `REQUIRED_TAGS = ("GPSLatitude", "GPSLongitude", "RelativeAltitude", "GimbalYawDegree", "GimbalPitchDegree", "DewarpFlag", "ImageWidth", "ImageHeight")`
  - `table_records(csv_path: Path, flight: str, seal: Seal) -> tuple[dict[str, dict], int]`: `{case-folded stem: {tag: text}}` and the number of rows dropped as not this survey.
  - `exif_records(paths: list[Path], exif=read_exif) -> dict[str, dict]`: same shape, from `exif(paths, tags=PHOTO_TAGS)`.
  - `read_height_offset(path: Path, flight: str, seal: Seal) -> Optional[tuple[float, str]]`: `(offset_m, method)` or None when the flight has no row.
  - `@dataclass(frozen=True) class Calibration`: `path: str, sha256: str, image_mode: str, width: int, height: int, fx: float, fy: float, cx: float, cy: float, k1: float, k2: float, k3: float`
  - `load_calibration(path: Path, image_mode: str) -> Calibration`
- Produces, in `pose_table.py`:
  - `POSE_SCHEMA = "symsorter.marks_pose/1"`, `POSE_FILE = "marks_pose.jsonl"`
  - `pose_path(survey_dir: Path) -> Path`
  - `read_pose_table(path: Path, flight: str) -> list[dict]` (missing file → `[]`; raises `PoseError("line N: …")`)
  - `append_pose_rows(path: Path, flight: str, rows: list[dict]) -> int`
  - `latest_poses(rows: list[dict]) -> dict[str, dict]`: case-folded image stem → that photo's row with the highest `pose_version`. **Task 7 reads the pose table only through this and `read_pose_table`.**
  - `position_source(rtk_flag) -> str`; `image_mode(dewarp_flag) -> Optional[str]`
  - `camera_for(mode: str, record: dict, calibrations: dict[str, Calibration]) -> Optional[tuple[str, str, dict]]`: `(calibration, calibration_sha256, camera)` or None when the photo has no usable calibration; raises `CalibrationError`.
  - `@dataclass class PoseReport`: `photos: int = 0, written: int = 0, unchanged: int = 0, from_table: int = 0, from_exif: int = 0, incomplete: int = 0, no_calibration: int = 0, unknown_image_mode: int = 0, calibration_size_mismatch: int = 0, not_this_survey: int = 0, rtk_fixed: int = 0, rtk_float: int = 0, gnss: int = 0, uncorrected: int = 0, corrected: int = 0`
  - `build_pose_rows(records: dict[str, dict], sources: dict[str, str], offset_m: float, method: str, calibrations: dict[str, Calibration], existing_rows: list[dict], now: str) -> tuple[list[dict], PoseReport]`
  - CLI: `symsorter marks-pose --survey DIR --sealed FILE --height-offsets FILE [--calibration-uncorrected FILE] [--calibration-corrected FILE] [--dry-run]`

**A pose row** (one JSON object per line; line 1 is `{"schema": POSE_SCHEMA, "survey": flight}`):

| Key | Value |
|---|---|
| `image` | picture file stem, as in the register's `image` |
| `pose_version` | integer, 1 upwards |
| `written` | time the row was written (ISO 8601, UTC) |
| `source` | `survey_table` or `exif` |
| `lat`, `lon` | camera position, WGS84 degrees |
| `easting`, `northing`, `crs` | the same position from `to_utm`, e.g. `EPSG:32750` |
| `position_source` | `rtk_fixed` (RtkFlag 50), `rtk_float` (34), else `gnss` |
| `rtk_flag` | the integer flag, or null when the photo has none |
| `absolute_altitude_m` | `AbsoluteAltitude`, or null |
| `height_raw_m` | `RelativeAltitude` |
| `height_offset_m`, `height_method` | from the offsets file |
| `height_m` | `height_raw_m + height_offset_m` |
| `heading_deg` | `GimbalYawDegree` (heading of the image top) |
| `flight_yaw_deg` | `FlightYawDegree`, or null |
| `gimbal` | `{"yaw": …, "pitch": …, "roll": … or null}` |
| `image_mode` | `uncorrected` (DewarpFlag 0) or `corrected` (DewarpFlag 1) |
| `image_wh` | `[width, height]` |
| `calibration` | `"photo_metadata"`, or the calibration file's path as given |
| `calibration_sha256` | sha256 of the calibration file's bytes; for `photo_metadata`, of `json.dumps(camera, sort_keys=True)` |
| `camera` | `{"fx", "fy", "cx", "cy", "k1", "k2", "k3"}`: the values a position is computed with |
| `photo_time` | `DateTimeOriginal` as read, or null |

**Decisions:**
- **Photos.** The photos of a survey are the picture files directly in the survey folder (suffix in `symsorter.outline.frames.IMAGE_EXTS`, not `._*`). A stem is checked with `seal.is_sealed_stem` and against the flight's site and day before anything of it is read; failures count in `not_this_survey`. Table rows get the same check on the name column before any other cell is read.
- **Input order.** When `survey_csv(folder)` returns a table, a photo with a row holding every `REQUIRED_TAGS` value takes its record from the table (`source: survey_table`). Every other photo is read with `exif_records` (`source: exif`). No table → every photo by EXIF. A photo still missing a required value after that counts in `incomplete` and gets no row.
- **Image name column** of the table: `NewName`, else `FileDest` (the rule of `exifpose._csv_rows`), reduced to its stem.
- **Height offsets file**: CSV with header `flight,offset_m,method`. It may list sealed flights: rows are filtered with `open_rows(rows, seal, flight_key="flight", stem_key=None)` before `offset_m` or `method` is read. The flight is compared case-folded. Raises `PoseError`, with no value in the message, when: a header column is missing; the flight has more than one row (`"the flight has more than one row in the offsets file"`); its `offset_m` is not a finite number; its `method` is empty.
- **A flight with no offset gets no pose rows.** The command prints `no height offset for this flight: no pose rows written` and `written: 0`, writes nothing, and exits 2.
- **`position_source`**: integer value of the flag 50 → `rtk_fixed`, 34 → `rtk_float`, anything else or absent → `gnss`.
- **`image_mode`**: integer value 0 → `uncorrected`, 1 → `corrected`; anything else or absent → None, the photo counts in `unknown_image_mode` and gets no row.
- **UTM zone**: `utm_zone` of the first photo by stem; that zone is passed to `to_utm` for every photo of the survey, so one survey has one `crs`.
- **Calibration file** (`symsorter.camera_calibration/1`): JSON `{"schema": …, "image_mode": "uncorrected" | "corrected", "camera": "<free text>", "width": W, "height": H, "fx", "fy", "cx", "cy", "k1", "k2", "k3"}`; `cx`, `cy` are absolute pixels. Optional `p1`, `p2` must be 0 or absent (`Pose` has no tangential terms). `load_calibration` raises `CalibrationError` for a wrong schema, a missing or non-finite number, non-zero `p1`/`p2`, or a file whose `image_mode` is not the mode it was supplied for.
- **Which calibration.** `calibrations` maps `image_mode` → `Calibration` for the files supplied: the option when given, else `calibration_<mode>.json` beside the pose table when it exists. For a photo of mode `m`:
  - `calibrations[m]` exists: use it. If its `width`/`height` differ from the photo's, the photo counts in `calibration_size_mismatch` and gets no row.
  - no file for `m` and a file for the other mode was supplied: `CalibrationError("photos in <m> mode but only the <other> calibration was supplied; refused")`. The whole run is refused and nothing is written. This is the spec's rule that the distortion model of an uncorrected-photo calibration is never applied to a corrected photo; the mirror case is refused the same way rather than mixing calibration sources in one survey.
  - no files at all: `calibration: "photo_metadata"`. From `parse_dewarp(DewarpData)`: `fx, fy`, `cx = W/2 + cx_offset`, `cy = H/2 + cy_offset`, and `k1, k2, k3` for an `uncorrected` photo, zeros for a `corrected` one. If `DewarpData` does not parse: a `corrected` photo uses `fx = fy = CalibratedFocalLength`, `cx, cy = CalibratedOpticalCenterX, CalibratedOpticalCenterY`, `k = 0`; an `uncorrected` photo counts in `no_calibration` and gets no row (its distortion is unknown).
- **Versions.** A candidate row equals a photo's latest row when every key but `pose_version` and `written` is equal; equal rows are not written (`unchanged`). If any row is to be written, all rows of this run carry `pose_version = 1 + max(existing versions, default 0)`. So an unchanged rerun writes nothing, and a new offset or calibration writes one new row per changed photo at one new version.
- **The file.** Same append rules as `register.append_rows`: header written when the file is new; a file whose last line has no newline is refused; a header for another survey is refused; all lines in one `write`, then `flush` and `os.fsync`. Floats are written as computed (no rounding).
- **The command** refuses `--height-offsets` and calibration paths inside a sealed folder; reads the existing pose table through `read_pose_table`; prints every `PoseReport` field as `name: N`; `--dry-run` appends nothing. It never prints a position, height, offset or path inside the survey.

- [ ] **Step 1: Write the failing tests.** Helper `_rec(**over)` returns a complete record of strings: `GPSLatitude "-20.0"`, `GPSLongitude "118.5"`, `RelativeAltitude "93.0"`, `AbsoluteAltitude "101.2"`, `GimbalYawDegree "30.0"`, `GimbalPitchDegree "-90.0"`, `GimbalRollDegree "0.0"`, `FlightYawDegree "28.0"`, `RtkFlag "16"`, `DewarpFlag "0"`, `DewarpData "2020-01-01;3600.0,3610.0,10.0,-5.0,-0.25,0.1,0.0,0.0,-0.02"`, `ImageWidth "5472"`, `ImageHeight "3648"`, `DateTimeOriginal "2020:01:01 09:30:15"`. Stem `S = "djip4_rgb_au_zzzb_20200101t093015_0042"`.
  - `test_marks_pose_table.py`:
    - `test_row_from_photo_metadata`: `build_pose_rows({S: _rec()}, {S: "survey_table"}, 7.0, "test fix", {}, [], NOW)` → one row with `pose_version == 1`, `height_raw_m == 93.0`, `height_offset_m == 7.0`, `height_m == 100.0`, `height_method == "test fix"`, `heading_deg == 30.0`, `gimbal == {"yaw": 30.0, "pitch": -90.0, "roll": 0.0}`, `flight_yaw_deg == 28.0`, `position_source == "gnss"`, `rtk_flag == 16`, `image_mode == "uncorrected"`, `image_wh == [5472, 3648]`, `calibration == "photo_metadata"`, `camera == {"fx": 3600.0, "fy": 3610.0, "cx": 2746.0, "cy": 1819.0, "k1": -0.25, "k2": 0.1, "k3": -0.02}`, `crs == "EPSG:32750"`, `abs(easting - 656921.667) < 0.005`, `abs(northing - 7787816.036) < 0.005`, `len(calibration_sha256) == 64`.
    - `test_position_source_from_rtk_flag`: `position_source(50) == "rtk_fixed"`, `("34") == "rtk_float"`, `(16) == "gnss"`, `(None) == "gnss"`.
    - `test_image_mode_from_dewarp_flag`: `image_mode("0") == "uncorrected"`, `(1.0) == "corrected"`, `(None) is None`, `("2") is None`.
    - `test_corrected_photo_has_no_distortion_terms`: `DewarpFlag "1"` → `camera["k1"] == camera["k2"] == camera["k3"] == 0.0`, `fx == 3600.0`.
    - `test_corrected_photo_without_dewarp_data_uses_the_calibrated_values`: `DewarpFlag "1"`, `DewarpData ""`, `CalibratedFocalLength "3666.6"`, centre `"2736.0"`, `"1824.0"` → `camera["fx"] == camera["fy"] == 3666.6`, `cx == 2736.0`.
    - `test_uncorrected_photo_without_dewarp_data_gets_no_row`: → `rows == []`, `report.no_calibration == 1`.
    - `test_unknown_image_mode_and_incomplete_get_no_row`: no `DewarpFlag` → `unknown_image_mode == 1`; no `RelativeAltitude` → `incomplete == 1`.
    - `test_supplied_calibration_is_named_with_its_hash`: `calibrations={"uncorrected": cal}` → `calibration == cal.path`, `calibration_sha256 == cal.sha256`, `camera["fx"] == cal.fx`.
    - `test_uncorrected_calibration_is_refused_for_a_corrected_photo`: `DewarpFlag "1"`, `calibrations={"uncorrected": cal}` → `pytest.raises(CalibrationError)`. And the mirror: `DewarpFlag "0"` with only `{"corrected": cal}` → `CalibrationError`.
    - `test_calibration_for_another_picture_size_gets_no_row`: → `calibration_size_mismatch == 1`.
    - `test_rerun_with_nothing_changed_writes_nothing`: second call with the first call's rows as `existing_rows` → `rows == []`, `unchanged == 1`.
    - `test_new_offset_is_a_new_row_at_a_new_version`: second call with offset 8.0 → one row, `pose_version == 2`, `height_m == 101.0`; `latest_poses(first + second)[S]["pose_version"] == 2`.
    - `test_one_zone_for_the_whole_survey`: photos at lon 119.99 and 120.01 → both rows `crs == "EPSG:32750"`.
    - `test_append_writes_header_then_rows_and_never_changes_earlier_lines`; `test_cut_off_last_line_is_refused_naming_the_line`; `test_table_for_another_survey_is_refused`.
  - `test_marks_pose_inputs.py`:
    - `test_table_records_use_newname_then_filedest_and_prefer_the_mrk_columns`: a CSV with `NewName`, `Latitude`, `LatitudeMrk` → the record's `GPSLatitude` is the `Mrk` value; a CSV with only `FileDest` and `Latitude` works too.
    - `test_table_row_of_a_sealed_stem_is_dropped_reading_only_its_name` (a `csv.DictReader` row wrapped as in plan 1's `test_sealed_rows_are_dropped_reading_only_the_flight`), counted in the returned int.
    - `test_exif_records_ask_for_photo_tags`: an injected `exif` records its `tags` argument → equals `PHOTO_TAGS`; the result is keyed by case-folded stem of `SourceFile`.
    - `test_height_offset_for_the_flight`: file with `ZZZB_20200101T0900,7,board fix` → `(7.0, "board fix")`; a flight not listed → None.
    - `test_offsets_row_of_a_sealed_flight_is_never_read` (the wrapped-row trick again).
    - `test_flight_listed_twice_or_with_a_bad_offset_is_refused` (Review Focus 4): two rows for the flight → `PoseError`; `offset_m` `"seven"`, `"nan"` or empty → `PoseError` whose message contains none of those cell values; empty `method` → `PoseError`.
    - `test_load_calibration`: a valid file → `Calibration` with `sha256 == hashlib.sha256(bytes).hexdigest()`; `image_mode` not the requested mode, `p1 = 0.001`, a missing `fx`, a wrong schema → each `CalibrationError`.
  - `test_marks_pose_command.py` (`CliRunner`; survey folder `ZZZB_20200101T0900` with two tiny JPEGs and an `AU_ZZZB_20200101T0900_survey_area_data.csv`; `monkeypatch` `symsorter.marks.pose_inputs.read_exif` to raise if called):
    - `test_pose_writes_one_row_per_photo`: exit 0, `written: 2`, `from_table: 2`, `marks_pose.jsonl` has 3 lines.
    - `test_pose_output_has_no_positions_or_heights`: the output contains none of `118.5`, `-20.0`, `656921`, `7787816`, `93.0`, `100.0`.
    - `test_pose_without_an_offset_for_the_flight_writes_nothing_and_says_so`: exit 2, the message above, no `marks_pose.jsonl`.
    - `test_pose_rerun_writes_nothing`; `test_pose_dry_run_writes_nothing`.
    - `test_pose_falls_back_to_exif_for_photos_the_table_lacks`: table with one of the two photos, `read_exif` monkeypatched to return a record for the other → `from_table: 1`, `from_exif: 1`.
    - `test_pose_refuses_the_uncorrected_calibration_on_corrected_photos`: `DewarpFlag 1` rows and `--calibration-uncorrected` → exit 1, one stderr line, no `marks_pose.jsonl`.
    - `test_pose_picks_up_calibration_files_beside_the_table`: `calibration_uncorrected.json` in the survey folder → rows name it.
    - `test_pose_refuses_a_sealed_survey_before_opening_it`.
    - `test_pose_bad_offsets_file_is_one_line` (Review Focus 4): duplicate flight rows → exit 1, exactly one stderr line, no pose file.
- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement** `read_exif`'s `tags` parameter, `pose_inputs.py`, `pose_table.py`, `commands/marks_pose.py` (`marks_pose_command(survey, sealed, height_offsets, calibration_uncorrected, calibration_corrected, dry_run)` under `@_guarded("pose")`), `PoseError` in `_SHOWN`, and `marks-pose` in `cli.py`. Apply any column names the Task 5 findings file lists to `TABLE_COLUMNS`.
- [ ] **Step 4: Run the three test files, `symsorter/tests/test_blind_exifpose.py` and `test_blind_survey_csv.py`, then the whole suite.**
- [ ] **Step 5: README**: a "Pose table" paragraph (the command, the offsets file header, the two calibration file names and the calibration JSON keys, the no-offset rule, the refusal rule). **Commit** (`feat(marks): per-survey pose table`)

---

### Task 7: Positions on register rows and `marks-locate`

**Files:**
- Create: `symsorter/marks/locate.py`
- Modify: `symsorter/marks/schema.py`, `symsorter/marks/state.py`, `symsorter/marks/matching.py` (`centre_of`, if Task 2 has not made it), `symsorter/commands/marks_pose.py`, `symsorter/cli.py`, `README.md`
- Test: `symsorter/tests/test_marks_locate.py`, changes to `test_marks_schema.py`, `test_marks_state.py`, additions to `test_marks_pose_command.py`

**Interfaces:**
- Consumes: `pose_table.read_pose_table`, `latest_poses`, `pose_path` (Task 6) and the pose-row keys `image, pose_version, easting, northing, crs, height_m, heading_deg, gimbal.pitch, camera`; `symsorter.review.pose.Pose`, `project`; `matching.centre_of`; `state.current_entries`.
- Produces:
  - `schema.POSITION_KEYS = ("easting", "northing", "crs", "pose_version", "method")`; `schema.POSITION_KIND = "position"`; `make_row(..., position: dict | None = None)`
  - `Entry.position: object = None` (the latest position dict, or None)
  - `locate.LOCATE_METHOD = "flat_plane/1"`; `locate.LOCATE_BY = "marks-locate"`
  - `@dataclass class LocateReport`: `located: int = 0, up_to_date: int = 0, no_pose: int = 0, not_projectable: int = 0`
  - `pose_for(row: dict) -> Pose`
  - `position_rows(flight: str, register_rows: list[dict], poses: dict[str, dict], now: str) -> tuple[list[dict], LocateReport]`
  - CLI: `symsorter marks-locate --survey DIR --sealed FILE [--dry-run]`

**Decisions:**
- **The row.** `make_row` adds the key `position` only when one is given, so rows without a position are byte-for-byte what plan 1 wrote. `validate_row` accepts an absent or null `position`; otherwise it must be an object with exactly `POSITION_KEYS`: `easting`, `northing` finite numbers, `crs` and `method` non-empty strings, `pose_version` an integer >= 1. Every `RowError` for a position names the key and never the value (`"position.easting must be a finite number"`).
- **A position row** is a row with `source.kind == "position"`. It is written by `marks-locate` only: `entry_id` of the entry; `image`, `shape`, `points`, `label`, `view`, `false_positive`, `source_label` copied from the entry's current state (they keep the row valid and say what was located); `certainty: "original"`; `by: "marks-locate"`; `time: now` with `time_is_import=True`; `source_ref: "pose-<pose_version>"`; `position: {...}`.
- **A position row carries no call.** In `state._resolve`, rows whose `source.kind` is `position` are set aside first: they take no part in the retraction check, the call, the shape, the conflict or the settled rule, so they can never bring back a retracted entry or change what an entry reads as. `Entry.position` is the `position` of the set-aside row, later than the entry's last retraction, with the highest `(pose_version, time, row_id)`; None when there is none. `n_rows` still counts every row.
- **What is located.** The pixel is `centre_of(entry.shape, entry.points, entry.bbox)`: the point itself, or the centre of the bounding box. `points` is never changed.
- **How.** `pose_for(row)` builds `Pose(stem=row["image"], easting, northing, h=row["height_m"], yaw=row["heading_deg"], tilt=90.0 + row["gimbal"]["pitch"], roll=0.0, **row["camera"], time=0.0)` (the convention of `exifpose.poses_from_exif`; the gimbal roll is recorded in the pose table and not used by `flat_plane/1`). The position is `project(pose, u, v)`, rounded to 3 decimals, with the pose row's `crs` and `pose_version` and `method: "flat_plane/1"`. `locate.py` opens no calibration file and no picture.
- **Which entries.** For each current entry: no pose row for its image (case-folded stem) → `no_pose`; `entry.position` already at that photo's latest `pose_version` → `up_to_date`; `project` raises `ValueError` → `not_projectable`, no row; otherwise one row, `located`.
- **Recomputing.** A position is recomputed only when the photo's pose version changes. A later change of the entry's shape at the same pose version does not move it.
- **The command** (`marks_locate_command(survey, sealed, dry_run)` under `@_guarded("locate")`): with no pose table it fails with `CommandError("no pose table for this survey; run marks-pose first")`. It reads the register with `read_open_register` and `_require_valid`, appends with `register.append_rows`, and prints `located`, `appended`, `up_to_date`, `no_pose`, `not_projectable` as `name: N`. Nothing else.
- `marks-match` and `matching.sort_detections` are not changed; they read `current_entries`, which position rows do not alter.
- Module docstrings in `schema.py` that say no geographic coordinates are stored are corrected.

- [ ] **Step 1: Change and write the failing tests.**
  - `test_marks_schema.py`: delete `test_no_geographic_fields`. Add:
    - `test_position_is_absent_unless_given`: `"position" not in make_row(...)`, and `not {"easting", "northing", "lat", "lon"} & set(row)` (positions never sit at the top level).
    - `test_row_with_a_position_validates`: `position={"easting": 656931.667, "northing": 7787816.036, "crs": "EPSG:32750", "pose_version": 1, "method": "flat_plane/1"}` passes `validate_row`.
    - `test_bad_positions_are_rejected_without_echoing_values`, parametrised: a missing key; an extra key `lat`; `easting` `float("nan")`; `easting` `"656931.667"`; `pose_version` 0; `pose_version` 1.5; `crs` `""` → each `RowError`, and for the two `easting` cases `"656931" not in str(e.value)`.
  - `test_marks_state.py`:
    - `test_latest_position_is_exposed`: an `original` row plus position rows at `pose_version` 1 and 2 → `e.position["pose_version"] == 2`; with no position row → `e.position is None`.
    - `test_position_row_does_not_change_the_call_or_the_shape`: a `checked` box row by `R-AAAA` (`turtle`/`deep`), then a later position row copied from it → `certainty == "checked"`, `by == "R-AAAA"`, `shape == "box"`; and `current_entries` with and without the position row differ only in `position` and `n_rows`.
    - `test_position_row_does_not_bring_back_a_retracted_entry`: mark row, retraction, later position row → `current_entries(rows) == []`.
    - `test_position_from_before_a_retraction_is_dropped`: mark, position, retraction, new mark row → `position is None`.
    - `test_position_rows_do_not_make_a_conflict_or_settle_anything`: a `checked` row by `R-AAAA` plus two position rows → `certainty == "checked"`, `conflict is False`.
  - `test_marks_locate.py`. Helper `_pose(**over)`: a pose row with `image` `S`, `pose_version` 1, `easting` 656921.667, `northing` 7787816.036, `crs` `"EPSG:32750"`, `height_m` 100.0, `heading_deg` 0.0, `gimbal` `{"yaw": 0.0, "pitch": -90.0, "roll": 0.0}`, `camera` `{"fx": 1000.0, "fy": 1000.0, "cx": 2000.0, "cy": 1500.0, "k1": 0.0, "k2": 0.0, "k3": 0.0}`.
    - `test_pixel_right_of_centre_is_east`: point entry at `[2100, 1500]` → position `easting == 656931.667`, `northing == 7787816.036`, `crs == "EPSG:32750"`, `pose_version == 1`, `method == "flat_plane/1"`.
    - `test_pixel_above_centre_is_north_when_heading_is_zero`: `[2000, 1400]` → `northing == 7787826.036`, `easting == 656921.667`.
    - `test_heading_90_turns_image_top_to_east`: `heading_deg` 90, `[2000, 1400]` → `easting == 656931.667`.
    - `test_box_is_located_at_its_centre`: box `[[2090, 1490], [2110, 1510]]` → the same position as the first test.
    - `test_position_row_shape`: the row has `source == {"kind": "position", "ref": "pose-1"}`, `by == "marks-locate"`, `certainty == "original"`, the entry's `entry_id`, `points` and `label`, and passes `validate_row`.
    - `test_entry_without_a_pose_is_counted`: `no_pose == 1`, no row.
    - `test_located_entry_is_not_located_again`: second call with the first call's rows added → `rows == []`, `up_to_date == 1`.
    - `test_new_pose_version_gives_a_new_position_row`: a pose at version 2 with `height_m` 200.0 → one row, `pose_version == 2`, `easting == 656941.667` for the `[2100, 1500]` point; the version-1 row is still in the list given to `current_entries`, which reads version 2.
    - `test_ray_at_the_horizon_is_counted_not_raised` (Review Focus 5): `gimbal.pitch` 0.0 → `not_projectable == 1`, no row.
    - `test_image_stem_case_does_not_matter`: pose `image` upper case, entry `image` lower case → located.
  - `test_marks_pose_command.py`:
    - `test_locate_appends_positions_and_prints_counts_only`: after `marks-pose`, `marks-locate` → exit 0, `located: 1`, `appended: 1`; the output contains no digit run of 5 or more (`re.search(r"\d{5,}", output) is None`); `marks-check` on the register still prints `ok`.
    - `test_locate_twice_appends_nothing`; `test_locate_dry_run_writes_nothing`.
    - `test_locate_without_a_pose_table_says_to_run_marks_pose`: exit 1, one line.
    - `test_locate_not_projectable_prints_no_coordinate` (Review Focus 5): pose pitch 0 → exit 0, `not_projectable: 1`, no digit run of 5 or more.
    - `test_locate_refuses_a_sealed_survey_before_opening_it`.
    - `test_match_is_unchanged_by_position_rows`: `marks-match` on a register before and after `marks-locate` writes identical `known.csv`, `new.csv` and `missed.csv`.
- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement** the schema change, the state change, `locate.py`, the command, and `marks-locate` in `cli.py`.
- [ ] **Step 4: Run the changed test files, then the whole suite.**
- [ ] **Step 5: README**: rewrite the section's opening sentence ("All positions are original picture pixels" becomes: pixel position is the primary record; a row may carry a provisional computed `position`), add a "Positions" paragraph (`marks-locate`, the `position` keys, provisional, recomputed as new rows, never printed, old table positions never read). **Commit** (`feat(marks): provisional ground positions from the pose table`)

---

### Task 8: Run on LAKE (controller only), push, report

**Probe on LAKE:** the controller runs this, not a subagent. Counts only in everything recorded or posted.

**Files:**
- Modify: `docs/superpowers/plans/2026-12-14-marks-register-pose-probe.md` (append a "Run" section)

- [ ] **Step 1: Offsets file.** Write, outside the repo and outside the survey folder, a CSV with header `flight,offset_m,method` and the one row `LAKE_20230502T1441,7,"board 2026-12-04 height fix, provisional"`.
- [ ] **Step 2: `marks-pose --dry-run`, then for real,** on LAKE with that file and no calibration files. Record every count. Expected: `photos` 2,316; `gnss` 2,316; `rtk_fixed` 0; `calibration` is `photo_metadata` on every row. Any `incomplete`, `no_calibration` or `unknown_image_mode` above 0 is recorded and reported, not fixed here.
- [ ] **Step 3: `marks-locate --dry-run`, then for real.** Record the counts; run it again and confirm `appended: 0`. Run `marks-check`.
- [ ] **Step 4: One sanity count, printed as a count only.** With a throwaway script: of the located entries, how many positions lie inside the bounding box of the camera positions in `marks_pose.jsonl` grown by 200 m. Expected: all. Record `N of M`.
- [ ] **Step 5: `marks-queue`** on LAKE for Nick's reviewer id (the controller looks it up in the reviewer registry) into a new folder outside the survey folder. Record the counts and the folder. Confirm the number of thumbnails equals `queued` and that `marks_queue.json` loads with `read_queue`. Do not import any labels: there are none until Nick has judged.
- [ ] **Step 6: Whole suite, then push** `feat/marks-register` (do not force-push) **and post on the board** (`/home/mor582/code/board/board.md`): a NOTE that register rows may now carry an optional `position` object and that `marks_pose.jsonl` exists beside the register (a format change another repo might read), then DONE with the branch name, the counts, the queue folder, and the GUI checks below.

**What Nick must check in the GUI** (agents cannot):

1. `symsorter-gui` opens the queue folder's `encoding_dinov3_000.npz` and shows every thumbnail; File > load classes takes `classes.yaml`; the keys 1 to 9 are `turtle_surface`, `turtle_just_below`, `turtle_deep`, `unsure`, `not_of_interest`, `waves`, `ocean`, `benthic`, `beach`, and the other seven classes can be reached.
2. The thing to judge is at the centre of each thumbnail and can be told apart from its neighbours without a drawn marker; thumbnails of marks at a picture edge show black beyond the edge.
3. After labelling a few and saving, the saved `classifications.json` holds the reviewer id the queue was built for (the grid reads the folder's `review.json`), and `marks-import --source grid_label --dry-run` on it reports those thumbnails as `built` with `unknown_class` empty.
4. Nothing in the grid (file name, tooltip, order) gives away the observer's label.

---

## Later (not in this plan; no tasks)

- `group_id` from positions (same animal across overlapping photos).
- The `manual_turtle_finds.csv` importer (finer labels and the 38 `turtle_blob` rectangles).
- The sealed-survey run, which Nick runs himself.
- `marks-index`.
- The laptop outbox and `marks-sync`.
- Viewers writing to the register (`marks-add`).
- Importing rejected thumbnails (blocked on the `*_crops_metadata.csv` files).
- Open from this plan: a reviewer who disagrees with the observer's `checked` sorted-thumbnail call makes the entry read `unsure` with `conflict` until an adjudication row exists, and no command writes adjudication rows yet.
