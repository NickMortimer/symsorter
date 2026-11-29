# SAM Drafts from ROI Boxes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Draft SAM outlines for training thumbs that need them (prompted with each turtle's original ROI box, run on deepthinker), merge them back on the laptop without touching existing outlines, and make the Outline viewer mark and skip sealed and dropped thumbs.

**Architecture:** Pure helpers in `symsorter/outline/` (survey lists, frame index, prompt planning) are unit-tested without SAM or Qt. Two typer commands (`outline-sam-drafts`, `outline-merge-drafts`) wire them together; SAM goes through the existing `sam_polygon` and is mocked in tests. The viewer gains two settings fields and a status banner driven by the same survey-list helper.

**Tech Stack:** Python ≥3.9, typer, Pillow, numpy, Ultralytics SAM (existing `symsorter.outline.backends`), PySide6, pytest.

**Spec:** `docs/superpowers/specs/2026-11-29-sam-drafts-design.md`

## Global Constraints

- Never change, replace or duplicate an existing outline unless `--redo-drafts` is given; locked polygons are never changed, even with it.
- A thumb with any turtle polygon (label `turtle`, `shape_type` `polygon`, as counted by `extract_polygons`) counts as outlined. A JSON with only boxes or no shapes counts as not outlined.
- Nothing is drafted for, and the viewer allows no edits to, thumbs whose flight is on the sealed list or the dropped list.
- Sealed/dropped matching: last path part of each id (`AU/MANGB/MANGB_20201029T1059` → `MANGB_20201029T1059`) compared with the ROI CSV `flight` column — the rule `outline-export-contract` uses today, moved, not copied.
- Draft flags: `draft: true`, `locked: false`, `backend: "sam"`, `source: "roi_box_sam"`, `det_index`, `sam_model`, `prompt_box` (thumb pixels, `[x1, y1, x2, y2]`).
- Zip layout: `<thumbs folder name>/<thumb stem>.json` per drafted thumb, plus `report.json`.
- Report counts (all keys always present): `drafted`, `polygons`, `extra_turtles`, `neighbour_cut`, `sealed`, `dropped`, `already_outlined`, `no_roi_row`, `no_frame`, `ambiguous_frame`, `window_mismatch`, `sam_failed`; plus `sam_model`.
- Merge counts: `merged`, `skipped_has_outline`, `no_thumb`.
- `outline-sam-drafts` never writes into the thumb folders.
- Frames: only copies over 1 MB that open are used. Never assume a frame size (P4 `FC6310` 4864x3648 or 5472x3648; P4RTK `FC6310R` 5472x3648).
- No change to `outline-export-contract` behaviour, the outline JSON format, or anything marine_objects reads.
- Logic out of widgets; Qt tests run with `QT_QPA_PLATFORM=offscreen`; SAM mocked in tests; don't commit model weights.
- Tests: `.venv/bin/python -m pytest symsorter/tests -q`. Two failures in `test_basic.py` are pre-existing; everything else must pass.

## Review Focus

1. A thumb outlined on the laptop *after* the zip was made must survive the merge — Task 5 `test_merge_rechecks_at_merge_time`.
2. A thumb near a frame edge (clamped window) must get its prompt box in the right place — Task 3 `test_prompt_box_near_frame_edge`.
3. A frame list holding a truncated copy (<1 MB) or a crop with the same capture time must not be chosen — Task 2 `test_small_and_crop_copies_ignored`.
4. A sealed-list file that is missing or empty must not crash the viewer — Task 6 `test_viewer_missing_sealed_list_is_no_list`.
5. A JSON whose existing shapes include non-turtle shapes (boxes, measurement lines) keeps them through merge — Task 5 `test_merge_keeps_other_shapes`.

---

### Task 1: Survey lists (sealed and dropped) in one place

**Files:**
- Create: `symsorter/outline/survey_lists.py`
- Modify: `symsorter/commands/outline_export_contract.py` (use the new helpers; `load_denylist` stays, as a wrapper)
- Test: `symsorter/tests/test_survey_lists.py`

**Interfaces:**
- Produces:
  - `read_id_list(path: Path) -> frozenset[str]` — ids one per line, blank and `#` lines ignored; raises `FileNotFoundError` if missing; returns empty set if no ids.
  - `flights_from_ids(ids: Iterable[str]) -> frozenset[str]` — last path part, empty dropped.
  - `@dataclass(frozen=True) SurveyLists(sealed: frozenset[str] = frozenset(), dropped: frozenset[str] = frozenset())` holding *flight* names, with `status_for_flight(flight: str | None) -> str` returning `"sealed" | "dropped" | "open" | "unknown"` (None → `"unknown"`; sealed wins over dropped) and `blocked(status: str) -> bool` as a module function (True for sealed/dropped).
  - `SurveyLists.from_files(sealed: Path | None, dropped: Path | None, *, strict: bool) -> tuple[SurveyLists, list[str]]` — strict: missing file raises; lenient: missing/empty file is treated as no list and a human note is returned in the list of notes.
  - `thumb_status(thumb_name: str, roi: RoiIndex | None, lists: SurveyLists) -> str` — `"unknown"` when roi is None or has no ok row.

- [ ] **Step 1: Write failing tests**

```python
def test_flights_from_ids():
    assert flights_from_ids(["AU/MANGB/MANGB_20201029T1059", " X_1/ ", ""]) == {"MANGB_20201029T1059", "X_1"}
def test_status_for_flight():
    L = SurveyLists(sealed=frozenset({"S_1"}), dropped=frozenset({"D_1", "S_1"}))
    assert [L.status_for_flight(f) for f in ("S_1", "D_1", "O_1", None)] == ["sealed", "dropped", "open", "unknown"]
def test_read_id_list_skips_comments(tmp_path): ...  # "# x\n\nAU/A/A_1\n" -> {"AU/A/A_1"}
def test_from_files_lenient_missing(tmp_path):
    lists, notes = SurveyLists.from_files(tmp_path / "nope.txt", None, strict=False)
    assert lists == SurveyLists() and len(notes) == 1
def test_from_files_strict_missing_raises(tmp_path): ...  # pytest.raises(FileNotFoundError)
def test_thumb_status_uses_roi_flight(tmp_path): ...  # ok row flight "SEAL_20240101T0900" -> "sealed"; name not in CSV -> "unknown"
```

- [ ] **Step 2: Run** `.venv/bin/python -m pytest symsorter/tests/test_survey_lists.py -q` — Expected: FAIL (module missing).
- [ ] **Step 3: Implement** `survey_lists.py`. Then in `outline_export_contract.py`: `load_denylist` calls `read_id_list` and keeps raising `typer.BadParameter` with the same messages for missing/empty; `export_contract` uses `flights_from_ids(denylist)` instead of the inline set.
- [ ] **Step 4: Run** the new tests and `symsorter/tests/test_outline_export_contract.py` — Expected: all PASS, export tests unchanged.
- [ ] **Step 5: Commit** `feat(outline): shared sealed/dropped survey lists`

---

### Task 2: Frame index on deepthinker

**Files:**
- Create: `symsorter/outline/frame_index.py`
- Test: `symsorter/tests/test_frame_index.py`

**Interfaces:**
- Produces:
  - `MIN_FRAME_BYTES = 1_000_000`
  - `@dataclass(frozen=True) FrameLookup(path: Path | None, status: str)` — status `"ok" | "no_frame" | "ambiguous_frame"`.
  - `FrameIndex.from_list(path: Path) -> FrameIndex` — plain text or `.gz`, one frame path per line; keeps only `.jpg/.jpeg` (any case), not starting `._`.
  - `FrameIndex.find(original_stem: str) -> FrameLookup` and `FrameIndex.size(path: Path) -> tuple[int, int]` (from the image header).

Lookup rule (the algorithm the tests pin):
1. Candidates whose filename *contains* `original_stem` (e.g. `DJIP4_RGB_AU_NEDS_20190527T095415_0442`) and whose file is ≥ `MIN_FRAME_BYTES` and opens with PIL. If any: all must have the same byte size → `ok` with the first sorted path; otherwise `ambiguous_frame`.
2. Else candidates whose filename contains the capture time (`\d{8}T\d{6}` from the stem), same size/open filter: one distinct byte size → `ok`; several → `ambiguous_frame`.
3. Else `no_frame`.
Index by capture time once at load so lookups don't scan the list.

- [ ] **Step 1: Write failing tests** (make small JPEGs; pad files over the threshold by monkeypatching `MIN_FRAME_BYTES` to e.g. 100 bytes rather than writing MBs)

```python
def test_exact_stem_found(tmp_path): ...            # one copy -> status "ok", path is it
def test_renamed_copy_found_by_time(tmp_path): ...  # only "neds_20190527T095415_0999.jpg" exists -> "ok"
def test_same_second_different_pictures_ambiguous(tmp_path): ...  # two different-size copies by time only -> "ambiguous_frame"
def test_exact_stem_beats_time_clash(tmp_path): ... # exact stem present + a different picture same second -> "ok", exact one
def test_small_and_crop_copies_ignored(tmp_path): ...  # tiny crop "705-..._0442_512_1024_...JPG" under threshold + truncated file -> not chosen
def test_gz_list_and_size(tmp_path): ...            # list gzipped; size() == (640, 480)
def test_missing_frame(tmp_path): ...               # -> FrameLookup(None, "no_frame")
```

- [ ] **Step 2: Run** `.venv/bin/python -m pytest symsorter/tests/test_frame_index.py -q` — Expected: FAIL.
- [ ] **Step 3: Implement** `frame_index.py`. Note a crop like `705-DJIP4_..._0442_512_1024_1152_1664_016990.JPG` contains the stem; the size filter is what excludes it.
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** `feat(outline): frame index by name and capture time`

---

### Task 3: Prompt planning, eligibility and the pixel check

**Files:**
- Create: `symsorter/outline/sam_drafts.py`
- Test: `symsorter/tests/test_sam_drafts_plan.py`

**Interfaces:**
- Consumes: `RoiRow`, `RoiIndex`, `crop_window_for_row` (`symsorter.outline.frames`); `CropWindow` (`symsorter.outline.mapping`).
- Produces:
  - `@dataclass(frozen=True) PromptBox(box: tuple[float, float, float, float], crop_basename: str, own: bool)`
  - `plan_prompts(row: RoiRow, roi: RoiIndex, frame_wh: tuple[int, int], thumb_names: set[str]) -> tuple[CropWindow, list[PromptBox], int]` — returns the thumb's window, prompt boxes in thumb pixels (own box first), and the `neighbour_cut` count.
  - `draft_eligibility(json_path: Path, *, redo: bool) -> str` — `"eligible" | "already_outlined"`.
  - `MATCH_MAX_MEAN_DIFF = 10.0` and `thumb_matches_frame(thumb_path: Path, frame_path: Path, crop: CropWindow, *, max_mean_diff: float = MATCH_MAX_MEAN_DIFF) -> bool` — greyscale mean absolute difference between the thumb and the frame cropped at `crop`.

Rules (from the spec):
- Own box: ROI box minus `crop.left/top`, clamped to `[0, crop.width] x [0, crop.height]`.
- Neighbours: `roi.same_frame(row.flight, row.original_stem)` excluding `row` itself. Overlapping the window (any intersection) is "in view". If its `crop_basename` is in `thumb_names` → skip (outlined in its own thumb). Else if its box is wholly inside the window → add as `PromptBox(..., own=False)`. Else → `neighbour_cut += 1`.
- Eligibility: no turtle polygons → eligible. With `redo`: eligible only if every turtle polygon is unlocked (`is_polygon_locked` False). Otherwise `already_outlined`.

- [ ] **Step 1: Write failing tests**

```python
def test_prompt_box_centre_frame(): ...       # box (290,190,310,210) in 640x480 -> own box == ROI box minus window.left/top, window from crop_window_for_row
def test_prompt_box_near_frame_edge(): ...    # box (5,5,25,25) in 640x480 -> window (0,0,224,224); own box == (5,5,25,25)
def test_neighbour_with_own_thumb_skipped(): ...   # second row same frame inside window, its crop_basename in thumb_names -> only 1 PromptBox
def test_neighbour_without_thumb_drafted(): ...    # same, not in thumb_names, wholly inside -> 2 PromptBoxes, second own=False
def test_neighbour_partly_inside_counted(): ...    # straddles window edge, no thumb -> 1 box, neighbour_cut == 1
def test_neighbour_outside_ignored(): ...          # no overlap -> 1 box, neighbour_cut == 0
def test_eligibility(tmp_path): ...  # no json / boxes-only json -> eligible; unlocked polygon -> already_outlined, with redo -> eligible; any locked -> already_outlined even with redo
def test_thumb_matches_frame(tmp_path): ...  # thumb cropped from a random-noise frame at crop -> True; same crop shifted 40 px -> False
```
Compute expected windows in the tests by calling `crop_window_for_row`, not by hand; the edge test is the one that must be literal.

- [ ] **Step 2: Run** `.venv/bin/python -m pytest symsorter/tests/test_sam_drafts_plan.py -q` — Expected: FAIL.
- [ ] **Step 3: Implement** `sam_drafts.py`.
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** `feat(outline): plan SAM prompts from ROI boxes`

---

### Task 4: `symsorter outline-sam-drafts`

**Files:**
- Create: `symsorter/commands/outline_sam_drafts.py`
- Modify: `symsorter/cli.py` (register beside `outline-export-contract`)
- Test: `symsorter/tests/test_outline_sam_drafts.py`

**Interfaces:**
- Consumes: Tasks 1–3; `iter_flat_thumbs`, `RoiIndex`; `sam_polygon`, `load_sam_model`, `DEFAULT_SAM_MODEL` (`symsorter.outline.backends`); `parse_thumb_filename`; `build_labelme_dict` or a blank LabelMe doc matching `_blank_doc` keys.
- Produces:
  - `run_sam_drafts(thumbs: list[Path], roi_csv: Path, lists: SurveyLists, frames: FrameIndex, out_zip: Path, *, model: Any, sam_model: str, device: str | None, limit: int | None = None, redo: bool = False) -> dict[str, Any]` — returns the report dict (Global Constraints keys).
  - `outline_sam_drafts_command(*, thumbs, roi_csv, denylist, dropped, frames_list, out, sam_model, device, limit, redo_drafts) -> int`
  - CLI options: `--thumbs` (repeatable), `--roi-csv`, `--denylist`, `--dropped` (optional), `--frames-list`, `--out`, `--sam-model` (default `DEFAULT_SAM_MODEL`), `--device`, `--limit`, `--redo-drafts`.

Order of checks per thumb (each failure increments its count and moves on): no ok ROI row → `no_roi_row`; status sealed → `sealed`; dropped → `dropped`; `draft_eligibility` → `already_outlined`; frame lookup → `no_frame` / `ambiguous_frame`; `thumb_matches_frame` False → `window_mismatch`; then one `sam_polygon(thumb, model=model, bboxes=list(box), ...)` per `PromptBox`. A SAM exception → `sam_failed` for that thumb and no JSON for it. `drafted` counts thumbs written; `polygons` all polygons; `extra_turtles` the `own=False` ones. `--limit` caps thumbs considered. `thumb_names` = basenames of all input thumbs. The JSON written to the zip is a full LabelMe doc containing the existing non-turtle shapes of the thumb's JSON (if any) plus the drafts. Load the SAM model once in the command, not in `run_sam_drafts`.

- [ ] **Step 1: Write failing tests** (fake model: an object; monkeypatch `symsorter.commands.outline_sam_drafts.sam_polygon` to return `DraftPolygon(points=box corners, backend="sam", flags={})`; build a 640x480 noise frame, cut the thumb from it with `crop_window_for_row`)

```python
def test_drafts_open_thumb_into_zip(tmp_path): ...       # zip has "<folder>/<stem>.json" with 1 polygon, flags source=="roi_box_sam", prompt_box set, locked False; report drafted==1
def test_skips_sealed_dropped_outlined_unknown(tmp_path): ...  # one thumb each -> counts sealed, dropped, already_outlined, no_roi_row ==1, nothing in zip for them
def test_window_mismatch_skipped(tmp_path): ...          # thumb not cut from the frame -> window_mismatch==1
def test_sam_failure_counted(tmp_path): ...              # patched sam raises -> sam_failed==1, no json
def test_report_has_all_keys(tmp_path): ...              # set(report) >= Global Constraints keys, report["sam_model"] set; report.json inside zip equals return value
def test_thumb_folders_untouched(tmp_path): ...          # snapshot of thumbs dir before == after
def test_cli_help_lists_options(): ...                   # CliRunner `outline-sam-drafts --help` contains --frames-list and --dropped
```

- [ ] **Step 2: Run** `.venv/bin/python -m pytest symsorter/tests/test_outline_sam_drafts.py -q` — Expected: FAIL.
- [ ] **Step 3: Implement** the command module and the CLI registration.
- [ ] **Step 4: Run** — Expected: PASS; then the full suite.
- [ ] **Step 5: Commit** `feat(cli): outline-sam-drafts writes ROI-box SAM drafts to a zip`

---

### Task 5: `symsorter outline-merge-drafts`

**Files:**
- Create: `symsorter/commands/outline_merge_drafts.py`
- Modify: `symsorter/cli.py`
- Test: `symsorter/tests/test_outline_merge_drafts.py`

**Interfaces:**
- Consumes: `draft_eligibility` (Task 3); `extract_polygons`, `set_turtle_polygons`, `labelme_path_for_thumb`.
- Produces:
  - `merge_drafts(source: Path, thumbs: list[Path], *, redo: bool = False) -> dict[str, int]` — `source` is a zip or an unzipped folder of the same layout; `report.json` is ignored.
  - `outline_merge_drafts_command(*, zip_path, thumbs, redo_drafts) -> int`; CLI `--zip`, `--thumbs` (repeatable), `--redo-drafts`.

Per entry `<folder>/<stem>.json`: find the `--thumbs` folder whose name equals `<folder>` and the thumb `<stem>.jpg` in it, else `no_thumb`. Re-read the thumb's JSON now; if `draft_eligibility(..., redo=redo)` is not eligible → `skipped_has_outline`. Else write the draft's turtle polygons with `set_turtle_polygons` (keeps other shapes already in the thumb's JSON) → `merged`.

- [ ] **Step 1: Write failing tests**

```python
def test_merge_into_empty_thumb(tmp_path): ...            # merged==1, polygon present, flags draft True
def test_merge_rechecks_at_merge_time(tmp_path): ...      # zip made, then thumb gets a hand outline -> skipped_has_outline==1, hand outline unchanged
def test_merge_keeps_other_shapes(tmp_path): ...          # existing rectangle shape survives
def test_merge_never_touches_locked_even_with_redo(tmp_path): ...
def test_merge_redo_replaces_unlocked(tmp_path): ...
def test_merge_no_thumb(tmp_path): ...                    # folder name not given / file missing -> no_thumb
def test_merge_from_folder(tmp_path): ...                 # unzipped copy works the same
```

- [ ] **Step 2: Run** `.venv/bin/python -m pytest symsorter/tests/test_outline_merge_drafts.py -q` — Expected: FAIL.
- [ ] **Step 3: Implement**.
- [ ] **Step 4: Run** — Expected: PASS; full suite.
- [ ] **Step 5: Commit** `feat(cli): outline-merge-drafts adds drafts only to thumbs still unoutlined`

---

### Task 6: Viewer marks and skips sealed/dropped thumbs; sync and docs

**Files:**
- Modify: `symsorter/ui/frame_settings.py` (`FrameSettings` gains `sealed_list: Path | None = None`, `dropped_list: Path | None = None`; QSettings keys `outline/sealed_list`, `outline/dropped_list`; two path rows with Browse… in the dialog)
- Modify: `symsorter/ui/outline_dialog.py`
- Modify: `scripts/slices-sync` (pull also includes `dropped_surveys.txt`)
- Modify: `README.md` (short section: the run on deepthinker and the merge, copying the commands from the spec's "How the run works"), `docs/slice-sync.md` (table row for `dropped_surveys.txt`)
- Test: `symsorter/tests/test_outline_viewer.py` (add), `symsorter/tests/test_survey_lists.py` if helpers grow

**Interfaces:**
- Consumes: `SurveyLists.from_files(..., strict=False)`, `thumb_status`, `blocked` (Task 1); `roi_csv_for`, `RoiIndex`.
- Produces in `OutlineViewerDialog` (the existing dialog class in `outline_dialog.py`):
  - `survey_status(thumb_path: Path) -> str` (cached RoiIndex per CSV path, lists loaded once at dialog start from frame settings)
  - a `QLabel` banner above the canvas, hidden for `open`; text exactly `Sealed survey: not for annotation`, `Dropped survey: not used for training`, `Survey unknown: no ROI row`
  - `_survey_blocked: bool` set in `refresh()`.

Behaviour: when blocked, canvas disabled, Save / Lock / SAM-tool buttons disabled, `save_current()` returns False without writing; `save_and_next()` on a blocked thumb just advances. `_advance_index(skip_done=True)` treats a blocked thumb as not needing work. Unknown: banner shown, editing allowed. Lenient-load notes appear in the status line once. No lists set → banner hidden for every thumb, behaviour as today.

- [ ] **Step 1: Write failing tests** (offscreen; settings passed in as `FrameSettings` the way existing viewer tests construct the dialog; write a ROI CSV with flights for an open and a sealed thumb)

```python
def test_viewer_sealed_banner_and_no_save(tmp_path): ...     # banner text exact; save_current() is False; JSON unchanged on disk
def test_viewer_dropped_banner(tmp_path): ...
def test_viewer_unknown_note_allows_edit(tmp_path): ...
def test_viewer_save_next_skips_sealed(tmp_path): ...        # entries [open_a(done), sealed, open_b(empty)] from open_a -> lands on open_b
def test_viewer_missing_sealed_list_is_no_list(tmp_path): ... # sealed_list points at missing file -> no crash, banner hidden, note in status
def test_frame_settings_roundtrip_lists(tmp_path): ...       # save/load keeps sealed_list and dropped_list (use an isolated QSettings path)
```
Plus a shell check for the sync filter: `bash -n scripts/slices-sync && grep -q "dropped_surveys.txt" scripts/slices-sync`.

- [ ] **Step 2: Run** `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest symsorter/tests/test_outline_viewer.py -q` — Expected: new tests FAIL.
- [ ] **Step 3: Implement** settings fields, dialog rows, banner, blocking, skip; sync include; docs.
- [ ] **Step 4: Run** the viewer tests, then the full suite with `QT_QPA_PLATFORM=offscreen`. Expected: PASS except the two pre-existing `test_basic.py` failures.
- [ ] **Step 5: Commit** `feat(ui): mark and skip sealed and dropped thumbs in the Outline viewer`

Needs a human GUI check (Nick): banner placement and readability; the two new fields in Set Survey Roots.

---

## After the plan (operational, not a task)

Once the 4090 is back: Nick copies thumbs + ROI CSV up (spec, "How the run works"), a `--limit 20` trial run, inspect a few drafts, then the full run, then Nick merges on the laptop.
