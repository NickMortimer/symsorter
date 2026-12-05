# Adjudication tool — Implementation Plan

> **For agentic workers:** you are a Cursor agent working one task of this plan. Read `AGENTS.md`, this header,
> the Global Constraints, the Review Focus and **your task only**. Work TDD: test, see it fail, implement, see it
> pass, commit on your task branch with the task's commit message. Do not push. Steps use checkbox syntax.

**Goal:** `symsorter adjudication-build` turns a blind set + its reviews + scored detections into a shuffled,
source-blind list of disputed points; an adjudication window judges them; `adjudication-subset` hands ~25 points
to each reviewer for the agreement check.

**Architecture:** Pure functions in `symsorter/blind/adjudicate.py` (clustering, disputed rule, controls,
files) over the decrypted key, review rows and detections; a small file contract module; a Qt dialog built on
the dot viewer's `_SliceView` and reference cell. The key is only ever read through a `gpg --decrypt` pipe.

**Tech Stack:** Python 3, numpy, scipy (`fcluster`), Pillow, typer, PySide6, system `gpg`. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-06-adjudication-tool-design.md` (approved by Nick 2026-12-06), which
implements §7a of `docs/superpowers/specs/2026-12-05-blind-skill-slices-design.md`.

## Global Constraints

- Never open anything in a sealed survey folder (`~/proj/slices/sealed_surveys.txt`). Develop on synthetic data;
  the LAKE test set under `~/proj/slices/lake_dot_v2/` is unsealed and its key decrypts with the test GNUPGHOME
  `~/proj/slices/lake_dot_v2/test_gnupg` (copy it into your own scratch dir; never commit it).
- Key and points-key plaintext never touch disk: read via `gpg --batch --decrypt` stdout pipe, write via
  `output.KeyWriter`.
- Ids and shuffles: `uuid.uuid4()` and `os.urandom`; tests inject uniforms. No seeded RNG in production paths.
- Nothing in a judge folder may reveal a point's source: file names are fresh uuid4s, `project.json` has only
  `point, image, x, y` per point, one ring style.
- Cluster radius 25 px; detection box grown 8 px; score floor default 0.3; controls 10% of agreed points.
- Answers, keys: `1` turtle_surface, `2` turtle_deep, `3` dugong, `4` ray, `5` shark, `6` other_animal,
  `N` not_animal, `U` cant_tell.
- Schemas: `symsorter.adjudication_project/1`, `symsorter.adjudication/1`, `symsorter.adjudication_points/1`
  (points-key records). Python: `/home/mor582/code/symsorter/.venv/bin/python -m pytest`, Qt with
  `QT_QPA_PLATFORM=offscreen`. CLI prints counts only.

## Review Focus

1. **A slice with no dots, no marks and no detections** → contributes no points, no crash. Test in Task 2
   (`test_empty_slice_no_points`).
2. **Two sources a few px apart, or a dot inside a detection box but > 25 px from its centre** → one point.
   Task 2 (`test_dot_in_grown_box_joins_cluster`).
3. **A review folder from a different set** (set uuid mismatch) → refuse before writing anything. Task 2
   (`test_review_from_other_set_refused`).
4. **A reviewer whose blind list is incomplete asks for a subset** → refused, nothing written. Task 4.
5. **Reopening a half-done adjudication, and Z after the last point** → resumes at the first unanswered point;
   Z steps back and a re-answer replaces the earlier one. Task 3.

---

## Dependency order

T1 → (T2, T3 in parallel) → T4.

### Task 1: Contract — marks in slice px in the key; adjudication files; key reader

**Files:**
- Modify: `symsorter/blind/pipeline.py` (slice key records)
- Create: `symsorter/blind/adjudication_files.py`
- Test: `symsorter/tests/test_blind_pipeline.py`, `symsorter/tests/test_blind_adjudication_files.py`

**Interfaces (Produces):**
- Each `kind: "slice"` key record gains `"marks": [{"mark_id", "label", "x", "y", "on_look": bool}]` — every
  turtle mark of the cell's animals in **slice pixels** (look-frame mark directly; marks on other frames projected
  `project(pose_of_mark_frame) → unproject(look_pose)` minus the window). Marks outside the 752 window are kept
  (the builder drops them).
- `read_gpg_jsonl(path: Path) -> list[dict]` — `gpg --batch --decrypt` to a pipe; non-zero exit → `ValueError`
  with gpg's message; never writes plaintext.
- `ANSWERS = {"1": "turtle_surface", "2": "turtle_deep", "3": "dugong", "4": "ray", "5": "shark",
  "6": "other_animal", "N": "not_animal", "U": "cant_tell"}`.
- `AdjProject(set_uuid, adjudication_uuid, judge, points: tuple[AdjPoint, ...], legend: dict)`,
  `AdjPoint(point: str, image: str, x: float, y: float)`; `save_adj_project(dir, p)`, `load_adj_project(dir)`
  (schema check; every image exists; exact key set `schema, set_uuid, adjudication_uuid, judge, points, legend`).
- `AdjRow(point, set_uuid, adjudication_uuid, judge, answer, time, seconds)`; `append_adj_row(path, row)` (fsync);
  `load_adj_rows(path) -> dict[str, AdjRow]` (last row per point wins; unknown answer → `ValueError`);
  `first_unanswered(p, rows) -> int | None`.

- [ ] **Step 1: Failing tests:** `test_slice_record_has_marks_in_slice_px` (fixture survey from
  `blind_fixtures.make_survey`: a turtle seen in 3 frames → the slice record lists 3 marks, the look-frame one with
  `on_look` true at its pixel minus the window, the others within 2 px of it); `test_read_gpg_jsonl_roundtrip`
  (tmp GNUPGHOME as in `test_blind_output.py`; written with `KeyWriter`) and `test_read_gpg_wrong_key_raises`;
  `test_adj_project_roundtrip_exact_keys`; `test_adj_rows_last_wins`; `test_unknown_answer_raises`;
  `test_first_unanswered`.
- [ ] **Step 2:** run, see them fail. **Step 3:** implement. **Step 4:** run them and the full suite.
- [ ] **Step 5: Commit** `feat(blind): adjudication file contract and marks in slice pixels`

### Task 2: Points builder and `symsorter adjudication-build`

**Files:**
- Create: `symsorter/blind/adjudicate.py`
- Modify: `symsorter/cli.py` (command `adjudication-build` next to `blind-slices`)
- Test: `symsorter/tests/test_blind_adjudicate.py`

**Interfaces:**
- Consumes: T1 `read_gpg_jsonl`, `AdjProject`, `AdjPoint`, `save_adj_project`; T5 `load_rows` (dots), `load_project`;
  T6 `KeyWriter`, `check_recipient`; T8b `build_legend` output (copy the set's `legend/` from any reviewer folder).
- Produces:
  - `Source(kind: str, ref: str, x: float, y: float, score: float | None, box: tuple | None)` — kind in
    `dot`, `mark`, `det`; ref = review uuid, mark id, or `det`.
  - `cluster_sources(sources: list[Source], radius=25.0, grow=8.0) -> list[list[Source]]` — single linkage at
    `radius` on positions; additionally a `det` joins the cluster of any `dot`/`mark` inside its box grown by `grow`.
  - `classify(cluster, reviewers_on_slice: list[str], has_model: bool) -> str` — `"agreed"` when every reviewer
    on the slice has a dot in it **and** (two reviewers, or the model has a det ≥ floor in it); else `"disputed"`.
  - `build_points(slices: list[dict], reviews: dict[str, dict[str, DotRow]], dets: dict[str, list], floor: float,
    uniform: Callable[[int], list[float]]) -> list[dict]` — per point: `point` (uuid4), `slice`, `x`, `y` (median of
    members), `status` (`disputed`/`control`), `members` (list of Source as dicts). Controls = ⌈10% of agreed⌉,
    chosen by the smallest uniforms; output order = sorted by a second uniform draw.
  - `write_judge_folder(out: Path, set_dir: Path, points, set_uuid, judge, recipient) -> AdjProject` — copies each
    used slice image to `images/<fresh uuid4>.jpg`, writes `project.json`, `legend/`, and
    `points_key.jsonl.gpg` (schema `symsorter.adjudication_points/1`: per point its slice, status, members, image
    uuid) via `KeyWriter`; `report.json` with counts only.
- CLI: `adjudication-build --set DIR --reviews DIR (repeatable, reviewer folders) --dets-dir DIR --thr-floor 0.3
  --judge NAME --out DIR --gpg-recipient ID`. Order: check recipient, `--out` must not exist, decrypt key, check
  every review's `set_uuid`, then build. Detections: `<dets-dir>/<flight>.jsonl` (flight = last part of the key's
  survey line), boxes whose centre is in the slice window, mapped to slice px.
- [ ] **Step 1: Failing tests:** `test_two_reviewers_agree_is_agreed`; `test_one_of_two_reviewers_is_disputed`;
  `test_single_reviewer_plus_model_is_agreed`; `test_single_reviewer_no_model_is_disputed`;
  `test_model_only_and_mark_only_disputed`; `test_det_below_floor_ignored`;
  `test_dot_in_grown_box_joins_cluster`; `test_sources_24px_apart_one_point_26px_two`;
  `test_controls_ten_percent_of_agreed` (injected uniforms; 20 agreed → 2 controls); `test_empty_slice_no_points`;
  `test_review_from_other_set_refused`; `test_judge_folder_has_no_source_hints` (only `project.json`, `images/`,
  `legend/`, `report.json` and `points_key.jsonl.gpg`; image names are not slice uuids; `project.json` points carry
  exactly `point, image, x, y`); `test_points_key_maps_back` (decrypt → each point's slice and members).
- [ ] **Step 2–4:** fail, implement, pass; full suite.
- [ ] **Step 5: LAKE run (numbers only):** the team lead provides `~/proj/slices/lake_dot_v2/full_set_marks/`
  (the same LAKE set with T1's `marks` field added to its key, Nick's `review.jsonl` in the reviewed folder; key
  decrypts with the test GNUPGHOME above). Run `adjudication-build` on it with dets dir
  `~/proj/slices/lake_dot_v2/dets` (also provided), out in your scratch dir. Report point counts by status and
  source pattern only. If that folder is missing, skip this step and say so.
- [ ] **Step 6: Commit** `feat(blind): adjudication points builder and CLI`

### Task 3: Adjudication window

**Files:**
- Create: `symsorter/ui/adjudication.py`
- Modify: `symsorter/ui/slice_review.py` (`open_slice_project_dialog` routes `symsorter.adjudication_project/1`
  to `AdjudicationDialog`, as it does for dot projects)
- Test: `symsorter/tests/test_blind_adjudication_ui.py`

**Interfaces:**
- Consumes: T1 `load_adj_project`, `load_adj_rows`, `append_adj_row`, `first_unanswered`, `ANSWERS`; the dot
  viewer's `_SliceView` zoom/pan and `_RefCell`/`_RefPopup` look from `symsorter/ui/dot_review.py` (import or
  factor shared pieces into a small module; do not copy-paste).
- Produces: `AdjudicationDialog(project_dir: Path, parent=None)`; `.answer(key: str)`; `.back()`; `.status_label`;
  `.ring_pos() -> QPointF` (image px of the current point).
- Behaviour (spec "Window"): whole 752 slice fitted, zoom/pan as the dot viewer, one ring (white outer, black
  inner, fixed screen radius ~14 px, hollow) on the point, nothing else drawn (no cell box, no dots). Status
  `point k / n · answer: <name or —>`. Keys in `ANSWERS` (and the reference-cell popup, 8 tiles: thumbs for the
  animal classes from `legend`, plain tiles for not animal / can't tell) answer, save a row with `seconds`, and
  advance; `Z` goes back one point (the old answer shows in the status; a new answer appends a row that wins).
  After the last point: "All points done". Opens at `first_unanswered`. Title "Adjudication"; no file names.
- [ ] **Step 1: Failing tests:** `test_opens_at_first_unanswered`; `test_answer_saves_and_advances`;
  `test_z_back_and_reanswer_last_wins`; `test_n_and_u_answers`; `test_ring_at_point_after_zoom` (wheel up, then
  `ring_pos` still equals the point's image px); `test_nothing_but_ring_drawn` (render to QImage of a uniform grey
  slice; non-grey pixels only within ring radius of the point); `test_title_has_no_file_names`;
  `test_routes_from_open_slice_project`.
- [ ] **Step 2–4:** fail, implement, pass; also `pytest symsorter/tests/test_blind_dot_ui.py -q`; full suite.
- [ ] **Step 5: Commit** `feat(blind): adjudication window`

### Task 4: Reviewer subsets and agreement report

**Files:**
- Modify: `symsorter/blind/adjudicate.py`, `symsorter/cli.py`
- Test: `symsorter/tests/test_blind_adjudicate_subset.py`

**Interfaces:**
- Consumes: T1, T2 (`points_key.jsonl.gpg`, `write_judge_folder`).
- Produces:
  - `adjudication-subset --adjudication DIR --set DIR --reviewer-dir DIR --n 25 --judge NAME --out DIR
    --gpg-recipient ID`: refuses unless the reviewer folder's `review.jsonl` has a row for every slice in its
    `project.json`; draws `n` disputed (not control) points whose slice is **not** in that reviewer's list
    (`os.urandom`); writes a judge folder as T2 (new image uuids, its own points key mapping each point back to the
    parent adjudication's point id).
  - `adjudication-agreement --adjudication DIR --subset DIR... --gpg-recipient-home` → prints and writes
    `agreement.json`: per subset judge, n compared, agreement with Nick overall, per answer class, and for
    turtle pooled (surface+deep both count as turtle), deep and surface separately; plus Nick's own consistency on
    controls (control answered as an animal class / total controls).
- [ ] **Step 1: Failing tests:** `test_subset_refuses_incomplete_reviewer`; `test_subset_excludes_own_slices`;
  `test_subset_excludes_controls`; `test_subset_points_map_to_parent`; `test_agreement_pooled_turtle`
  (Nick deep, reviewer surface → pooled agree, deep/surface disagree); `test_control_consistency`.
- [ ] **Step 2–4:** fail, implement, pass; full suite.
- [ ] **Step 5: Commit** `feat(blind): adjudication subsets and agreement report`

**Human GUI check (Nick):** run the LAKE adjudication folder in the window; judge all points; then one subset
as a reviewer would.
