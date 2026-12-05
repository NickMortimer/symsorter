# Blind skill-review slices — Implementation Plan

> **For agentic workers:** you are a Cursor agent working one task of this plan. Read `AGENTS.md`, this
> header, the Global Constraints, the Review Focus and **your task only**. Work TDD: test, see it fail,
> implement, see it pass, commit on your task branch. Do not push. Do not edit other tasks' files unless
> your task's **Files** list says so. Steps use checkbox (`- [ ]`) syntax.

**Goal:** `symsorter blind-slices` turns sealed surveys into a blind, probability-sampled slice set for 4
reviewers with an encrypted audit key, plus a dot-review window to mark animals in it.

**Architecture:** A pure-Python package `symsorter/blind/`: EXIF pose and height fit → ground cells, looks and
animals → strata, predictor scores and land/boat exclusion → sequential Poisson sampling, interleave and
reviewer assignment → outputs (images, `slices.csv`, gpg-encrypted key, report). The dot viewer is a small Qt
dialog over a pure `DotState`. Every step is a function with injected inputs (EXIF rows, encoder, uniforms) so
tests run on a synthetic survey.

**Tech Stack:** Python 3, numpy, scipy, Pillow, typer (existing CLI), PySide6, system `exiftool` and `gpg`.
No new Python dependencies (no pyproj, no cryptography).

**Spec:** `docs/superpowers/specs/2026-12-05-blind-skill-slices-design.md` (approved by Nick 2026-12-05).
Section numbers below (§1…§6) refer to it.

## Global Constraints

- **Never open, list, read or run anything inside a sealed survey folder.** The sealed list is
  `~/proj/slices/sealed_surveys.txt`. Develop on synthetic data and on LAKE only:
  `/mnt/raid/fielddata1/Nick/turtle_stuff/surveys/AU/LAKE/LAKE_20230502T1441` (unsealed).
- Never print coordinates, survey names or frame names from a run's results into logs you return; the CLI
  prints counts only.
- Slice/review ids: `uuid.uuid4()` (os.urandom). Uniforms for ordering: `os.urandom`. No seeded RNG in
  production paths; tests inject values.
- Key plaintext never touches disk: written only through a `gpg --encrypt --recipient` stdin pipe.
- Slice: cell 624 px + margin 64 px each side = 752×752 window, JPEG quality 92, no EXIF/XMP/ICC.
- Defaults: `--budget 1900`, `--shares 0.25,0.25,0.50`, λ = 0.3, ε = 0.01, `--double 0.25`, 4 reviewers,
  `--exclude '*/GRAV/*'`, kNN k = 5, height-offset grid −5…+15 m step 0.5, min 10 repeat pairs.
- Schemas: `symsorter.blind_slices/1`, `symsorter.dot_project/1`, `symsorter.dot_review/1`,
  `symsorter.blind_set/1`, `symsorter.dets_manifest/1`, `symsorter.model_card/1`.
- Provenance (spec §5 "Provenance"): every set names the predictor model card + weights sha256 it was drawn
  with; nothing refers to a model by path alone.
- Dot classes, in key order 1–6 then U: `turtle_surface, turtle_deep, dugong, ray, shark, other_animal, unsure`.
- Python: run tests with `/home/mor582/code/symsorter/.venv/bin/python -m pytest`. Qt tests with
  `QT_QPA_PLATFORM=offscreen`.
- Don't commit model weights, `.venv/`, data, or anything under `~/proj`.

## Review Focus

1. **A cell with an Oceane turtle that the kNN calls beach/boat** → must stay in M (never excluded).
   Test in Task 7 (`test_turtle_cell_never_excluded`).
2. **Budget larger than the eligible cells** (small survey set) → take everything (π = 1), no crash, the report
   says so. Test in Task 3 (`test_pips_n_ge_N_all_one`) and Task 7 (`test_budget_exceeds_population`).
3. **A frame with no labelme JSON, or no GPS/RelativeAltitude** → counted in the report (frames without
   labelme / without pose), frame without pose dropped, run continues. Test in Task 1 and Task 7.
4. **gpg recipient missing or wrong** → refuse before any work, nothing written to `--out`.
   Test in Task 6 (`test_bad_recipient_refuses_before_work`).
5. **Rerunning into an existing `--out`** → refuse (never overwrite a set or mix two key files).
   Test in Task 7 (`test_out_exists_refuses`).

---

## Dependency order

T1 (pose/exif/marks) → T2 (cells). T3 (sampling), T4 (exclusion), T5 (dots contract) are independent.
T6 (outputs) needs T5. T7 (pipeline + CLI) needs T1–T6. T8 (dot viewer) needs T5.

### Task 1: EXIF pose, height-offset fit, labelme marks

**Files:**
- Modify: `symsorter/review/pose.py` (add `unproject`)
- Create: `symsorter/blind/__init__.py`, `symsorter/blind/exifpose.py`, `symsorter/blind/marks.py`
- Test: `symsorter/tests/test_blind_exifpose.py`, `symsorter/tests/test_blind_marks.py`

**Interfaces:**
- Produces:
  - `pose.unproject(p: Pose, e: float, n: float) -> tuple[float, float]` — inverse of `project`; closed form
    when k1=k2=k3=0, else Newton on `project` (tol 1e-3 px).
  - `exifpose.SENSOR_MM: dict[str, tuple[float, float]]` — EXIF `Model` → sensor (width, height) mm. Must
    include `FC6310R`, `FC6310`, `FC6310S` (13.2, 8.8). Unknown model → `ValueError` naming the model.
  - `exifpose.LocalFrame(lat0: float, lon0: float)` with `.to_xy(lat, lon) -> (x, y)` and
    `.to_latlon(x, y)`: local equirectangular metres, R = 6378137 (Claude's call: replaces UTM; no pyproj).
  - `exifpose.read_exif(paths: list[Path]) -> list[dict]` — `exiftool -n -json` in batches of 500 with tags
    GPSLatitude, GPSLongitude, RelativeAltitude, GimbalYawDegree, GimbalPitchDegree, Model, FocalLength,
    ImageWidth, ImageHeight, DateTimeOriginal. Values like `"+74.90"` parse as float.
  - `exifpose.poses_from_exif(rows: list[dict], frame: LocalFrame, offset: float) -> tuple[dict[str, Pose], list[str], dict[str, str]]`
    (as built: third dict = camera source per stem, `"dewarp"` from XMP DewarpData or `"nominal"`)
    — returns poses by frame stem and the stems dropped for missing fields. `h = RelativeAltitude + offset`,
    `yaw = GimbalYawDegree`, `tilt = 90 + GimbalPitchDegree`, `roll = 0`, `fx = fy = FocalLength/sensor_w·ImageWidth`,
    `cx, cy = W/2, H/2`, k = 0, time from DateTimeOriginal.
  - `exifpose.flights(poses) -> dict[str, int]` — flight index per stem, split at > 60 s gaps.
  - `exifpose.fit_height_offset(rows, frame, marks: list[Mark], grid=np.arange(-5, 15.01, 0.5), min_pairs=10)
    -> tuple[float | None, dict]` — None if fewer than `min_pairs`; dict has `pairs`, `spread_at_0`,
    `spread_best`. Pairs: same-label turtle marks on frames 1–3 apart in time order within a flight that are
    mutual nearest neighbours on the ground at offset 0 within 4 m; pairs are fixed, then for each grid offset
    the score is the median ground distance of the pairs; return the argmin.
  - `marks.Mark(frame: str, label: str, u: float, v: float, mark_id: str)` (frozen dataclass),
    `mark_id = f"{stem}#{shape_index}"`.
  - `marks.TURTLE_LABELS = ("turtle_deep", "turtle_surface")`.
  - `marks.read_labelme(path: Path) -> list[Mark]` — `point` shapes and `circle` shapes (centre = first point);
    other shape types ignored. Missing file → `[]`.

- [ ] **Step 1: Write failing tests**
  - `test_unproject_roundtrip`: for poses with tilt 0/5°, yaw 0/37/−83.8°, k zero and k1=0.01, pixels
    (0,0),(2736,1824),(5000,3000): `unproject(p, *project(p, u, v))` within 0.01 px.
  - `test_poses_from_exif_lake_row`: the LAKE row (Model FC6310R, FocalLength 8.8, RelativeAltitude "+74.90",
    pitch −88, yaw −83.8, 5472×3648) with offset 7 → h 81.9, tilt 2.0, fx ≈ 3648.0, cx 2736.
  - `test_missing_gps_dropped`: a row without GPSLatitude is in the dropped list, not in poses.
  - `test_unknown_model_raises`.
  - `test_fit_height_offset_recovers_planted`: synthetic flight (20 frames along a line, 30 m spacing,
    RelativeAltitude 60, true offset +7), 30 ground turtles, marks rendered with the true pose via
    `unproject` → fit returns 7.0 ± 0.5 and `spread_best < spread_at_0`.
  - `test_fit_too_few_pairs_none`.
  - `test_read_labelme_points_and_circles`, `test_read_labelme_missing_file_empty`.
  - `test_read_exif_lake_frame` (skip if LAKE path missing): Model `FC6310R`, RelativeAltitude float.
- [ ] **Step 2: Run, verify they fail** — `pytest symsorter/tests/test_blind_exifpose.py symsorter/tests/test_blind_marks.py -v`
- [ ] **Step 3: Implement** the interfaces above.
- [ ] **Step 4: Run, verify they pass**; also `pytest symsorter/tests/test_review_*.py -q` (pose.py is shared).
- [ ] **Step 5: LAKE check (record in the commit message, numbers only):** fit LAKE's offset from its EXIF and
  labelme files; expect 5–9 m (LAKE was fitted at about +7 m). Print only the offset, pair count and spreads.
- [ ] **Step 6: Commit** `feat(blind): EXIF pose, height-offset fit, labelme marks`

### Task 2: Ground cells, looks, animals, strata, predictor

**Files:**
- Create: `symsorter/blind/cells.py`
- Test: `symsorter/tests/test_blind_cells.py`, `symsorter/tests/blind_fixtures.py` (synthetic survey helper,
  reused by T7)

**Interfaces:**
- Consumes: T1 `Pose`, `project`, `unproject`, `Mark`, `flights`.
- Produces:
  - `SLICE_PX = 624`, `MARGIN_PX = 64`, `WINDOW_PX = 752`.
  - `cell_side(poses: dict[str, Pose]) -> float` = 624 × median(h / fx).
  - `Look(frame: str, u: float, v: float)` (frozen) with `.window() -> (x0, y0)` =
    `(round(u) - 376, round(v) - 376)`.
  - `build_cells(poses, wh: dict[str, tuple[int, int]], side: float) -> tuple[dict[tuple[int, int], Look], int]`
    — covered cells (key = grid (i, j), cell = [i·side, (i+1)·side) × [j·side, (j+1)·side) in the LocalFrame)
    and the count of uncovered cells (centre inside ≥1 footprint, not covered). Covered by a frame when the
    752 window around the centre pixel is inside the image and all 4 cell corners project inside the image
    with ≥ 64 px to spare. Look = covering frame with the centre pixel nearest the image centre; ties → the
    earliest frame by time.
  - `Animal(aid: str, marks: tuple[Mark, ...], x: float, y: float, cell: tuple[int, int], split: bool)`.
  - `cluster_animals(marks: list[Mark], poses, flight_of: dict[str, int], side: float) -> list[Animal]` —
    turtle labels only; single linkage at side/2 within a flight (scipy `fcluster` 'single'); position =
    median; `split` = its marks' ground points fall in > 1 cell.
  - `strata(covered: set, excluded: set, turtle_cells: set) -> dict[tuple[int, int], str]` — M = covered
    turtle cells (never excluded); N = covered, not excluded, 8-neighbour of M; R = the rest of covered,
    not excluded.
  - `predictor(look: Look, dets: list[list[float]]) -> float` — max score of `[x1, y1, x2, y2, score]` with box
    centre inside the window; 0 if none.
- [ ] **Step 1: Failing tests** with a synthetic survey from `blind_fixtures.make_survey(n_lines=3,
  frames_per_line=8, h=60, overlap=0.7, turtles=[...])` returning poses, wh, marks (rendered with `unproject`),
  dets:
  - `test_cell_side_from_gsd`; `test_every_covered_cell_has_full_window`;
  - `test_look_is_most_nadir` (brute force over frames on the fixture);
  - `test_tie_goes_to_earliest_frame`;
  - `test_repeat_marks_cluster_to_one_animal` (one turtle seen in 3 frames → 1 animal);
  - `test_two_turtles_far_apart_two_animals`;
  - `test_strata_m_n_r` (hand grid: M at (5,5) → its 8 neighbours N; excluded neighbour not N; excluded M
    stays M);
  - `test_predictor_max_inside_window_only`.
- [ ] **Step 2: Run, fail.** **Step 3: Implement.** **Step 4: Run, pass.**
- [ ] **Step 5: Commit** `feat(blind): ground cells, looks, animals, strata, predictor`

### Task 3: Sampling — weights, πps, sequential Poisson, interleave, reviewer assignment

**Files:**
- Create: `symsorter/blind/sampling.py`
- Test: `symsorter/tests/test_blind_sampling.py`

**Interfaces (all pure numpy):**
- `urandom_uniform(n: int) -> np.ndarray` — n floats in (0, 1) from `os.urandom` (uint64 / 2**64, zeros
  replaced by the smallest positive).
- `weights(scores: np.ndarray, lam: float = 0.3, eps: float = 0.01) -> np.ndarray` —
  `(1-lam)*(s+eps)/sum(s+eps) + lam/N`, sums to 1.
- `pips(n: float, w: np.ndarray) -> np.ndarray` — π = min(1, n·w) with iterative capping: capped units get 1,
  the remaining n − #capped is spread over the others in proportion to w, repeat until none exceed 1. Sum = n
  (all ones if n ≥ N).
- `allocate(budget: int, shares: dict[str, float], counts: dict[str, int]) -> dict[str, int]` — stratum targets;
  a stratum with fewer cells than its share is take-all and the remainder goes to the others in proportion
  to their shares, repeated; rounding by largest remainder so the total = min(budget, Σcounts).
- `stratum_weights(survey: np.ndarray, scores: np.ndarray, lam, eps) -> np.ndarray` — W_i = (N_hs/N_h) ·
  w_si, w_si = `weights` within the cell's survey; sums to 1 over the stratum. For stratum M pass scores = 1.
- `sp_order(W: np.ndarray, u: np.ndarray) -> np.ndarray` — indices sorted by ξ = u/W ascending.
- `interleave(take: dict[str, int]) -> list[str]` — length Σtake; position k goes to the stratum with the
  largest deficit `share·k − count_so_far` (share = take/Σtake), ties M, N, R.
- `assign(n: int, reviewers: list[str], double: float = 0.25) -> list[tuple[str, ...]]` — position p is a
  double when `p % round(1/double) == round(1/double) − 1`; doubles take the pairs of
  `itertools.combinations(reviewers, 2)` in turn; singles go round-robin, continuing the turn so each
  reviewer's total load differs by at most 1.

- [ ] **Step 1: Failing tests:**
  - `test_weights_sum_one_and_floor` (min ≥ λ/N);
  - `test_pips_sum_and_cap` (sum = n, max ≤ 1, a dominant weight gets 1);
  - `test_pips_n_ge_N_all_one`;
  - `test_allocate_take_all_m` (counts M=100, N=900, R=5000, budget 1900 → M=100, N+R=1800 in ratio 1:2);
  - `test_allocate_budget_exceeds_population`;
  - `test_stratum_weights_proportional_allocation` (two surveys 300/100 cells equal scores → W sums 0.75/0.25);
  - `test_sp_order_inclusion_matches_pips` — 20,000 replicates, N=200 with skewed scores, n=40: the empirical
    inclusion frequency of the first n of `sp_order(W, u)` is within 0.03 of `pips(40, W)` for every unit;
  - `test_interleave_prefix_shares` (take M=475, N=475, R=950: every prefix k has each stratum count within 1 of
    share·k);
  - `test_assign_load_balance` (n=1920, 4 reviewers: 480 doubles, each pair 80, each reviewer 600±1, every
    slice ≥1 reviewer, no reviewer twice on one slice).
- [ ] **Step 2: Run, fail.** **Step 3: Implement.** **Step 4: Run, pass.**
- [ ] **Step 5: Commit** `feat(blind): weights, pips, sequential Poisson order, interleave, assignment`

### Task 4: Land/beach/boat exclusion by kNN on reject golden kinds

**Files:**
- Create: `symsorter/blind/exclude.py`
- Test: `symsorter/tests/test_blind_exclude.py`

**Interfaces:**
- Consumes: `symsorter.review.crops.crop_pair`, `symsorter.review.contract.load_embeddings/combined`,
  `symsorter.review.encode.Encoder` protocol (callable `list[Image] -> (n, D)`, attribute `name`).
- Produces:
  - `LAND_KINDS = ("beach", "boat")`; `PROBE_PX = 96` (Claude's call: a detector-sized box at the cell centre,
    the scale the golden crops were taken at).
  - `load_bank(golden_root: Path) -> tuple[np.ndarray, list[str], str]` — embeddings (combined tight+context,
    as the review uses), kind per row, encoder name. For `reject`, read **v2 and v1** manifests: kind =
    `reason.split(":")[0].strip()` with any `" (vN)"` suffix removed (`"waves (v4): …"` → `waves`); for every
    other class's newest version, kind = `"animal"`. Dedupe by item id.
  - `probe_box(look: Look) -> tuple[float, float, float, float]` — 96 px square at the look's centre pixel.
  - `embed_looks(looks, image_path_of, encoder) -> np.ndarray` — `crop_pair` per look, encode tight and
    context, combine as `combined` does.
  - `land_like(emb: np.ndarray, bank: np.ndarray, kinds: list[str], k: int = 5) -> np.ndarray[bool]` — majority
    (≥3 of 5) of the top-k cosine neighbours are in LAND_KINDS.
  - Encoder name mismatch between bank and encoder → `ValueError`.
- [ ] **Step 1: Failing tests** with a fake encoder (deterministic vectors) and a tmp golden root
  (`reject/v1`, `reject/v2`, `turtle/v1` manifests + `embeddings.npz` written with
  `contract.save_embeddings`): `test_kind_from_reason`, `test_load_bank_v1_and_v2_dedup`,
  `test_land_like_majority`, `test_encoder_mismatch_raises`.
  Plus `test_real_bank_loads` (skip if `~/proj/review/golden` missing): kinds ⊇ {waves, benthic, ocean, beach,
  boat, animal}.
- [ ] **Step 2–4:** fail, implement, pass.
- [ ] **Step 5: Commit** `feat(blind): beach/boat exclusion by kNN on reject golden kinds`

### Task 5: Dot project and dot review contract + DotState

**Files:**
- Create: `symsorter/blind/dots.py`
- Test: `symsorter/tests/test_blind_dots.py`

**Interfaces:**
- `PROJECT_SCHEMA = "symsorter.dot_project/1"`, `REVIEW_SCHEMA = "symsorter.dot_review/1"`,
  `DOT_CLASSES` (Global Constraints), `KEYS = {"1": ..., ..., "6": "other_animal", "U": "unsure"}`.
- `DotProject(set_uuid: str, review_uuid: str, reviewer: str, slices: tuple[str, ...], slice_px: int = 624, margin_px: int = 64,
  classes: tuple[str, ...] = DOT_CLASSES)`; `save_project(dir, p)` → `dir/project.json` with exactly the keys
  `schema, set_uuid, review_uuid, reviewer, slices (list of {"slice": uuid, "image": "images/<uuid>.jpg"}), slice_px,
  margin_px, classes`; `load_project(dir) -> DotProject` (raises `ValueError` on wrong schema or missing image).
- `Dot(x: float, y: float, cls: str)`; `DotRow(slice: str, set_uuid: str, review_uuid: str, reviewer: str, time: str,
  dots: tuple[Dot, ...], seconds: float)`; `append_row(path, row)` (one JSON line, `schema` field, fsync);
  `load_rows(path) -> dict[str, DotRow]` (last row per slice wins; bad class → `ValueError`).
- `first_not_done(p: DotProject, rows) -> int | None`.
- `DotState(slice: str)`: `.cls` (default `turtle_surface`), `.set_class(key)`, `.click(x, y)` (removes the
  nearest dot within 12 px, else adds one with `.cls`), `.undo()`, `.dots`, `.row(set_uuid, review_uuid,
  reviewer, seconds) -> DotRow` (as built). `load_project` also checks each image file exists.
- [ ] **Step 1: Failing tests:** project round trip and exact key set; wrong schema raises; append/load last
  wins; `first_not_done`; click add/remove/undo (undo of a removal restores the dot); `set_class("3")` →
  dugong; unknown key ignored.
- [ ] **Step 2–4:** fail, implement, pass.
- [ ] **Step 5: Commit** `feat(blind): dot project and dot review contract`

### Task 6: Outputs — slice images, reviewer folders, slices.csv, report, gpg key

**Files:**
- Create: `symsorter/blind/output.py`
- Test: `symsorter/tests/test_blind_output.py`

**Interfaces:**
- Consumes: T5 `DotProject`, `save_project`.
- Produces:
  - `check_recipient(recipient: str) -> None` — `gpg --batch --list-keys <r>`; non-zero → `ValueError`.
  - `class KeyWriter` context manager `KeyWriter(path: Path, recipient: str)`: starts
    `gpg --batch --yes --trust-model always --encrypt --recipient R --output path` with stdin pipe;
    `.write(record: dict)` writes one JSON line; exit closes stdin and raises if gpg fails (and removes `path`).
  - `write_slice(src: Path, x0: int, y0: int, out: Path) -> None` — 752×752 crop, re-encoded from a fresh
    `Image.new("RGB")` paste, JPEG quality 92, no exif/icc/xmp.
  - `write_slices_csv(path, rows: list[dict])` — first line `# symsorter.blind_slices/1`, columns
    `slice_uuid, review_uuids, stratum, survey_index, order, pi, w, oceane_turtles, predictor_score`
    (`review_uuids` joined by `;`).
  - `write_report(path, report: dict)` — adds `"schema": "symsorter.blind_slices/1"`.
  - `sha256_file(path) -> str`.
  - `load_model_card(path) -> dict` — schema `symsorter.model_card/1`, required keys `name, weights_sha256,
    train_run, train_lists (list of {path, sha256}), chosen_by, date`; else `ValueError`.
  - `load_dets_manifest(dets_dir) -> dict` — `<dets-dir>/manifest.json`, schema
    `symsorter.dets_manifest/1`, required `card_sha256, weights_sha256, thr, script, script_commit, date,
    flights ({flight: {frames, lines}})`; else `ValueError`.
  - `write_set_card(set_dir, card: dict)` → `set.json` (schema `symsorter.blind_set/1`) and `README.md`
    (fixed text: what the set is, how drawn, "never train on this set; one scoring per final model",
    `benchmark_uses.jsonl`). The card must not contain any survey name or path (assert in tests).
- [ ] **Step 1: Failing tests** (fixture: tmp `GNUPGHOME` with
  `gpg --batch --passphrase '' --quick-gen-key blind-test@example.invalid default default never`; skip if
  gpg missing):
  - `test_key_roundtrip` (decrypt with gpg → same JSON lines);
  - `test_key_plaintext_never_on_disk` (write a marker string; after close, no file under tmp contains it
    in plaintext);
  - `test_bad_recipient_refuses_before_work`;
  - `test_slice_has_no_metadata` (source JPEG with EXIF GPS + ICC → output `getexif()` empty, no `icc_profile`,
    no `exif`/`xmp` in `info`, size 752×752);
  - `test_slices_csv_header_and_columns`;
  - `test_model_card_and_manifest_validation` (missing key → ValueError);
  - `test_set_card_has_no_paths_or_survey_names`.
- [ ] **Step 2–4:** fail, implement, pass.
- [ ] **Step 5: Commit** `feat(blind): slice images, csv, report and gpg-only key writer`

### Task 7: Pipeline and `symsorter blind-slices` CLI

**Files:**
- Create: `symsorter/blind/pipeline.py`
- Modify: `symsorter/cli.py` (new typer command `blind-slices`, next to `review-build`)
- Modify: `README.md` (short "Blind skill slices" section: what it does, the command, the sealed rule)
- Test: `symsorter/tests/test_blind_pipeline.py` (uses `blind_fixtures.make_survey`, writes JPEG frames)

**Interfaces:**
- Consumes: everything above.
- `run(opts: BlindOptions, *, exif_reader=read_exif, encoder=None, uniform=urandom_uniform) -> dict` (the
  report). `BlindOptions` dataclass mirrors the CLI.
- CLI options: `--surveys FILE` (lines `country/site/flight`, `#` comments), `--survey-root DIR` (repeatable;
  first root containing the survey wins), `--dets-dir DIR` (`<flight folder name>.jsonl`, lake_dets format:
  `{"frame", "wh", "dets": [[x1,y1,x2,y2,score], ...]}`; missing file → survey refused with a count in the
  report), `--golden-root DIR`, `--out DIR` (must not exist), `--budget 1900`, `--shares 0.25,0.25,0.50`,
  `--lam 0.3`, `--eps 0.01`, `--reviewers a,b,c,d`, `--double 0.25`, `--exclude GLOB` (repeatable, default
  `*/GRAV/*`, matched against the survey line), `--height-offsets FILE` (CSV `survey,offset`),
  `--gpg-recipient ID` (required), `--predictor-card FILE` (required, the frozen model's `model.json`),
  `--device`. The dets dir must have a manifest whose `weights_sha256` equals the card's, else refuse before
  any work. `set.json` + `README.md` written with the set uuid; the same uuid goes in `report.json`, the key's
  run record, and every reviewer's `project.json` (`set_uuid`).
- Order of work: validate args, `check_recipient`, `--out` must not exist → then per survey: EXIF → fit offset
  (override / median fallback of fitted flights) → poses → cells → marks/animals → exclusion (turtle cells
  never excluded) → strata, predictor; then allocate, weights, per-stratum `sp_order` with one global
  `uniform` draw, `interleave`, take the prefix, `assign`; write images (survey's look frame), reviewer
  folders (`reviewer-<uuid>/`, project + images for that reviewer only, in global order), `slices.csv`, key
  records (spec §5: per slice, per survey, run, per animal; include fitted offsets and spreads), report.
- Stdout: counts only, plus the effort table (spec §8: slice reviews, unique, doubles, hours at 20 and 30 s
  per slice per reviewer).
- [ ] **Step 1: Failing tests** (2 synthetic surveys, one under `X/GRAV/...` to be excluded, fake encoder that
  marks chosen cells as beach):
  - `test_end_to_end_counts` (report counts match fixture: surveys used 1, excluded 1, strata sizes);
  - `test_no_leak` — under every `reviewer-*` folder: only `project.json` and `images/*.jpg`; no file contains
    the survey name, a frame stem, or `LAKE`/`GRAV`; images have no EXIF; reviewers' project.json has the
    exact T5 key set;
  - `test_reviewer_lists_follow_global_order`;
  - `test_doubles_in_two_reviewers_only`;
  - `test_turtle_cell_never_excluded`; `test_budget_exceeds_population`; `test_out_exists_refuses`;
  - `test_frames_without_labelme_or_pose_counted`;
  - `test_key_decrypts_and_maps_back` (decrypt, check each slice uuid → the fixture frame and window, and the
    window pixels equal the slice image pixels within JPEG tolerance).
  - `test_cli_help_lists_blind_slices` (typer CliRunner);
  - `test_dets_manifest_must_match_card` (mismatched weights sha → refused, nothing written);
  - `test_set_card_written` (set uuid identical in set.json, report.json, key, project.json files).
- [ ] **Step 2–4:** fail, implement, pass. Then the full suite: `pytest symsorter/tests -q`.
- [ ] **Step 5: LAKE smoke (unsealed; numbers only):** run on LAKE with `--budget 200`, a test key, dets
  `~/proj/train/2026-12-01-thumbboxes/lake_dets.jsonl` (symlink as `<flight>.jsonl` in a scratch dets dir),
  `--out` in the scratch folder. Report counts and timing; write a contact sheet of 40 excluded looks to the
  scratch folder for the team lead to inspect.
**Lead notes for Task 7 (2026-12-05, after reviewing T1–T6 as built):**
- `poses_from_exif` returns `(poses, dropped, sources)`; count `sources` values ("dewarp"/"nominal") per survey in
  the key's survey record and in the report (counts only).
- **DewarpFlag guard (modify `symsorter/blind/exifpose.py` + its test):** request EXIF `DewarpFlag` too; use the
  DewarpData k1–k3 only when `DewarpFlag` is 0 or absent. When it is 1 (image already dewarped in camera), keep
  DewarpData fx/fy/cx/cy but set k = 0. Test both cases.
- `DotState.row(set_uuid, review_uuid, reviewer, seconds)`; `load_project` checks images exist, so write images
  before any test loads a project.
- **Failed run must not look finished:** write `report.json` and `set.json` last. If anything raises after
  `--out` is created, write `<out>/FAILED` (one line: the exception type only, no paths) before re-raising.
  Test: an encoder that raises mid-run → `FAILED` exists, `report.json` and `set.json` do not.
- `write_set_card` refuses any key containing "survey" and any string containing `/`: use `n_flights`, not
  `n_surveys`; refer to the predictor by card sha256 and name, never by path.
- `cells.build_cells` takes ~2 min per LAKE-size survey; print per-survey progress as `survey k/K` (no names).
- LAKE smoke: use the frozen detector, not thumbboxes. Card:
  `~/proj/models/frozen/r03c-266be6b17ab8/model.json`; dets: `~/proj/train/2026-12-03-r03c/lake_dets_c.jsonl`
  symlinked as `<flight>.jsonl` in a scratch dets dir, plus a scratch `manifest.json` you write for it
  (card_sha256 = sha256 of model.json, weights_sha256 from the card, thr 0.3, script
  `2026-12-01-ablation/predict_fast.py`, script_commit "unknown", flights from the dets file). Golden root: ask
  nothing — find the reject golden kinds T4 uses in `symsorter/blind/` and its tests; if a needed path is not
  discoverable, say so in the report and skip exclusion for the smoke run.
- [ ] **Step 6: Commit** `feat(blind): blind-slices pipeline and CLI`

### Task 8: Dot review window

**Files:**
- Create: `symsorter/ui/dot_review.py`
- Modify: `symsorter/ui/slice_review.py` (`open_slice_project_dialog`: if `project.json` has schema
  `symsorter.dot_project/1`, open `DotReviewDialog` instead)
- Test: `symsorter/tests/test_blind_dot_ui.py` (`QT_QPA_PLATFORM=offscreen`)

**Interfaces:**
- Consumes: T5 `load_project`, `load_rows`, `append_row`, `first_not_done`, `DotState`, `KEYS`.
- `DotReviewDialog(project_dir: Path, parent=None)`: shows the 752 image scaled to fit, with a thin 1 px box
  marking the 624 cell (margin outside it); dots drawn as class-coloured rings with the class key; a status
  line `slice k / n · class: <name>`; nothing else (no score, stratum, boxes, file names). Starts at
  `first_not_done`. Keys: 1–6, U set class; click toggles a dot (image pixel coords); Z undo; D saves the row
  (`seconds` = wall time on the slice) and advances; after the last slice shows "All slices done".
  Rows go to `project_dir/review.jsonl`.
- [ ] **Step 1: Failing tests:** opens at first not done; key 3 then click → dot class dugong at the clicked
  image pixel (map widget → image coords via the dialog's `to_image(QPointF)`); click on a dot removes it;
  Z restores; D appends a row and advances; reopen resumes; window title and labels contain no file name.
- [ ] **Step 2–4:** fail, implement, pass; also `pytest symsorter/tests/test_slice_review_ui.py -q`.
- [ ] **Step 5: Commit** `feat(blind): dot review window`

**Human GUI check (Nick):** open a reviewer folder from the LAKE smoke set; place, remove, undo dots; D through
5 slices; close and reopen.

### Task 8b: Dot viewer — wheel zoom, solid markers, class legend with golden thumbs (Nick 2026-12-05)

Nick's requests after seeing T8: zoom with the mouse wheel; markers solid with a black ring; each class shown as
a thumbnail from the golden thumbs with its name and key letter underneath.

**Files:**
- Modify: `symsorter/ui/dot_review.py`, `symsorter/blind/pipeline.py`
- Create: `symsorter/blind/legend.py`
- Test: `symsorter/tests/test_blind_dot_ui.py`, `symsorter/tests/test_blind_legend.py`,
  `symsorter/tests/test_blind_pipeline.py` (update `test_no_leak` for the `legend/` folder)

**Behaviour:**
- **Zoom/pan — exactly as the existing slice review / OutlineCanvas (Nick: "it should work exactly the same
  way"):** copy its behaviour, not an approximation: wheel zooms about the pointer with `zoom_at_pointer` and the
  same 1.15 step and limits as `symsorter/ui/outline_dialog.py`; pan with middle-drag, right-drag and Alt+left-drag,
  same cursor feedback. Read OutlineCanvas `wheelEvent`/`mousePressEvent`/`mouseMoveEvent`/`mouseReleaseEvent`
  and match them; share the helpers rather than duplicating maths. Left click (no Alt) still adds/removes dots,
  mapped through the current zoom (`to_image` correct at any zoom). Every new slice opens fitted; key `F` refits.
- **Markers:** filled disc in the class colour, 2 px black ring, radius 7 **screen** px whatever the zoom.
  The key letter next to the disc is dropped (the colour and the legend carry the class).
- **Legend:** a row (wrapping) of tiles in key order 1–6, U. Each tile: a 96 px thumbnail, then the class name,
  then the key letter (`1` … `6`, `U`) underneath. The current class tile is highlighted; clicking a tile selects
  that class (same as pressing its key). A class with no thumbnail shows a plain tile in its marker colour.
- **Legend thumbs (`legend.py`):** `build_legend(golden_root: Path, out_dir: Path, exclude_surveys: set[str]) ->
  dict[str, str | None]` writes `out_dir/<class>.jpg` per dot class, re-encoded from a fresh `Image.new("RGB")`
  paste (no EXIF/ICC/XMP), 96×96. Source: the golden library's newest version per class, using the first item in
  manifest order: `turtle_surface` / `turtle_deep` = first `turtle` item with that `label`; `ray`, `shark`,
  `dugong` = first item of that class dir if it exists; `other_animal`, `unsure` = none. Skip any item whose
  `survey_id` last path part is in `exclude_surveys` (pass the flights being sliced) and take the next. Returns
  class → `legend/<class>.jpg` or None.
- **Pipeline:** each `reviewer-<uuid>/` gets `legend/` from `build_legend` (same files for all reviewers).
  `project.json` gains `"legend": {class: "legend/<class>.jpg" | null}` — update T5's exact key set, its test, and
  `load_project` (missing legend key → treat as all null, so old projects still open; a listed legend file must
  exist). The key's run record lists the golden version and item id used per class.
- `test_no_leak` now allows exactly `project.json`, `images/`, `legend/`; legend files are named only
  `<class>.jpg`, contain no EXIF, and no file contains a survey or frame name.
- **Tests:** wheel up then `to_image` maps a click to the right image pixel; right-drag pans and adds no dot;
  `F` refits; marker draws with a black ring (render to QImage, sample the ring pixel); legend tiles in key order
  with name and letter; clicking a tile sets the class; `build_legend` on a tmp golden tree (with a survey to
  exclude); a class with no source → None and a plain tile.

**Human GUI check (Nick):** zoom and pan feel; marker size; legend legibility.

### Task 8c: Dot viewer class selection works like the review window's reference cell (Nick 2026-12-06)

Replaces 8b's legend row. Model it on `feat/review-session` `symsorter/ui/review_window.py`: `_RefCell`,
`_RefPopup`, `_RefThumb`, `_draw_band`, `_draw_swatch`, `POPUP_THUMB = 96`, and the X toggle. Read that branch
with `git show feat/review-session:symsorter/ui/review_window.py`; copy the look and behaviour, not its review
logic (no sort switch, no seeds, no reject brush, no C key).

- **Reference cell** (top-left of the dot window, beside the slice): the current class's first golden thumb, the
  class name and key letter, the marker colour as the brush band (`_draw_band` style), and the previous class as
  a small swatch (`_draw_swatch` style). A class without a thumb shows its marker colour.
- **Click the cell → reference popup** (`Qt.Popup`, same dark style): one row per dot class in key order 1–6, U;
  each row shows **every** legend thumb of that class at 96 px, with the class name and key letter under the row's
  first thumb. Clicking any thumb (or a class's plain tile) selects that class and closes; Esc or a click outside
  closes.
- **X** swaps the current and previous class (as the review's "toggle the last two animals"). Keys 1–6, U still
  select directly; every selection updates the cell and the swatch.
- **Legend files:** `build_legend` now writes all items of the source version per class:
  `legend/<class>_<k>.jpg` (k = 1…n, manifest order, sealed-excluded items skipped). `project.json` `"legend"`
  becomes `{class: ["legend/<class>_1.jpg", ...]}` (empty list when none); `load_project` accepts the 8b form and
  a missing key (old projects still open). Update the leak test's file-name rule to `<class>_<k>.jpg`.
- **Tests:** cell shows the current class name and letter; clicking the cell opens a popup with 7 rows in key
  order and the right thumb counts; clicking a ray thumb selects ray and closes; Esc closes without change; X
  swaps current/previous and back; key 3 then X then X → dugong; swatch shows the previous class.

**Human GUI check (Nick):** compare side by side with the review window's reference cell and popup.
