# Stage 5: score the sealed surveys — Implementation Plan

> **For agentic workers:** you are a Cursor agent. Read `AGENTS.md`, this header, the Global Constraints, the
> Review Focus and the task. TDD, commit on your branch with the task's message, do not push.

**Goal:** one command Nick runs on deepthinker that scores every frame of every sealed, non-GRAV survey with the
frozen detector, resumably, and writes `<dets-dir>/<flight>.jsonl` plus the `manifest.json` that
`symsorter blind-slices` requires.

**Architecture:** the predictor (`predict_fast.py` and the two modules it imports) is copied into the repo under
`scripts/blind/` so the manifest can name a git commit. Pure logic (survey list, card check, manifest,
completeness) lives in `symsorter/blind/scoring.py` with tests; `scripts/blind/score_sealed.py` is a thin CLI
that runs the predictor once per flight as a subprocess with the rfdetr venv.

**Tech Stack:** Python 3; the predictor runs under `/home/mor582/proj/train/venv-rfdetr/bin/python`;
the wrapper and tests under `/home/mor582/code/symsorter/.venv/bin/python`.

**Spec:** roadmap `docs/superpowers/plans/2026-12-05-skill-review-roadmap.md` stage 5 and spec
`docs/superpowers/specs/2026-12-05-blind-skill-slices-design.md` §5 "Detection manifest".

## Global Constraints

- **No agent opens, lists or reads a sealed survey folder or a dets dir made from them.** Tests use synthetic
  folders and a fake predictor; the only real run is on LAKE (unsealed) into a scratch dir.
- The wrapper prints counts only (`survey k/K: frames N, lines M, complete|incomplete`), never a survey, flight or
  frame name. The predictor's own stdout/stderr go to `<dets-dir>/logs/<k>.log` (named by index, not flight).
- Manifest schema `symsorter.dets_manifest/1`, keys exactly: `schema, card_sha256, weights_sha256, thr, script,
  script_commit, date, flights` with `flights = {<flight>: {"frames": int, "lines": int}}` (as `output.load_dets_manifest`
  validates). `script` = `scripts/blind/predict_fast.py`; `script_commit` = `git rev-parse HEAD`.
- Default `--thr 0.2` (below the adjudication floor 0.3). Default `--exclude '*/GRAV/*'`. Surveys file format and
  `--survey-root` resolution exactly as `symsorter blind-slices` (reuse its parser).

## Review Focus

1. **GPU drops mid-flight** (predictor exits non-zero) → wrapper stops, manifest records that flight's current
   `lines`, a rerun resumes and completes it. `test_rerun_resumes_after_failure`.
2. **Weights file doesn't match the card** → refuse before any predictor run. `test_weights_sha_mismatch_refused`.
3. **Uncommitted changes under `scripts/blind/` or in `symsorter/blind/scoring.py`** → refuse (the commit would not
   describe the code that ran). `test_dirty_tree_refused` (inject the git status function).
4. **A survey line that resolves under no root** → counted as missing, others still run, exit status non-zero at
   the end. `test_missing_survey_counted`.
5. **A flight with zero JPEGs** → recorded `frames 0, lines 0`, not complete, reported. `test_empty_flight_incomplete`.

---

### Task 1: scoring module, predictor copy, wrapper, set-card manifest hash

**Files:**
- Create: `scripts/blind/predict_fast.py`, `scripts/blind/predict_frames.py`, `scripts/blind/predict_multi.py`
  (copies of `~/proj/train/2026-12-01-ablation/predict_fast.py`, `~/proj/train/2026-11-30-trial/predict_frames.py`,
  `~/proj/train/2026-12-01-ablation/predict_multi.py`; only change: replace the `sys.path.insert` lines with an
  insert of the script's own directory), `scripts/blind/score_sealed.py`, `symsorter/blind/scoring.py`
- Modify: `symsorter/blind/pipeline.py` (`set.json` and the key's run record gain `"dets_manifest_sha256"`),
  `README.md` (short "Scoring sealed surveys (stage 5)" section with the command)
- Test: `symsorter/tests/test_blind_scoring.py`, `symsorter/tests/test_blind_pipeline.py`

**Interfaces (scoring.py):**
- `card_weights(card_path: Path) -> tuple[dict, Path, str]` — loads the card (`output.load_model_card`), the
  weights file `card_path.parent / "weights.pt"`, its sha256; mismatch with `card["weights_sha256"]` → `ValueError`.
- `plan_flights(surveys_file, roots, exclude) -> tuple[list[tuple[str, Path]], int, int]` — (flight, folder) to
  score, count excluded, count missing.
- `count_frames(folder) -> int` (top-level `*.jpg`/`*.JPG`, as the predictor lists them), `count_lines(jsonl) -> int`
  (complete JSON lines only).
- `write_manifest(dets_dir, card_sha, weights_sha, thr, commit, flights: dict) -> Path` (atomic: temp + rename).
- `run_all(flights, dets_dir, weights, thr, predict: Callable[[Path, Path, Path, float, Path], int], ...) -> dict`
  — per flight call `predict(folder, weights, out_jsonl, thr, log_path)` (returns exit code), then update counts and
  rewrite the manifest after every flight; stop at the first non-zero exit.
- CLI (`scripts/blind/score_sealed.py`): `--surveys FILE --survey-root DIR... --card model.json --dets-dir DIR
  [--thr 0.2] [--exclude GLOB...] [--limit N (frames per flight, for smoke tests only; manifest then marks
  incomplete)]`. Real `predict` = subprocess
  `[venv-rfdetr python, scripts/blind/predict_fast.py, folder, f"{weights}={out}", "--thr", thr]`.

- [ ] **Step 1: Failing tests:** the five Review Focus tests; `test_manifest_keys_exact`;
  `test_manifest_loads_with_load_dets_manifest`; `test_excluded_grav_not_run`; `test_output_names_by_flight`;
  `test_cli_prints_no_names` (fake predictor; capture stdout; assert no flight string appears);
  `test_set_card_has_dets_manifest_sha` (pipeline fixture: `set.json["dets_manifest_sha256"]` equals sha256 of the
  dets dir's manifest, and the key run record carries it).
- [ ] **Step 2–4:** fail, implement, pass; full suite.
- [ ] **Step 5: LAKE smoke (numbers only):** surveys file with the LAKE line
  `AU/LAKE/LAKE_20230502T1441`, root `/mnt/raid/fielddata1/Nick/turtle_stuff/surveys`, card
  `~/proj/models/frozen/r03c-266be6b17ab8/model.json`, `--limit 30`, dets dir in your scratch. Check that the 30
  lines match the same frames in `~/proj/train/2026-12-03-r03c/lake_dets_c.jsonl` (same boxes within 1 px, scores
  within 0.01). Report counts, seconds per frame, and the match result only. Check `nvidia-smi` first; if the GPU
  is busy or missing, skip and say so.
- [ ] **Step 6: Commit** `feat(blind): stage-5 sealed scoring wrapper with manifest`
