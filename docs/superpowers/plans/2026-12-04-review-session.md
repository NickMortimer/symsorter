# Review Session Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A view-once turtle review session in SymSorter: fixed no-scroll screens ranked 80% detector score / 20% seed similarity, T/R/U/Z keys, golden strip, centre zoom, append-only decision log, plus the deepthinker commands that build candidates and the golden library.

**Architecture:** Follows the Slice review pattern: a pure-Python contract module (`symsorter/review/contract.py`) for the files, a Qt-free engine (`engine.py`) holding pool/ranking/seeds/undo, a session (`session.py`) binding files to the engine, and a thin PySide6 window (`symsorter/ui/review_window.py`). Builder and golden commands (`build.py`, `golden.py`) run on deepthinker and share `crops.py` / `encode.py`.

**Tech Stack:** Python ≥3.9, numpy, scipy (`scipy.stats.rankdata`, installed with scikit-learn), scikit-learn (KMeans), Pillow, PySide6, typer, transformers (DINOv2-base via `symsorter.clip_encode.load_dinov3_model`), pytest.

**Spec:** `docs/superpowers/specs/2026-12-04-review-session-design.md`

## Global Constraints

- Schemas: candidates `symsorter.review_candidates/1`, decisions `symsorter.review_decisions/1`, golden manifest `symsorter.review_golden/1`.
- Blend: `rank = 0.8 · score_pct + 0.2 · sim_pct`; `score_pct` = percentile of detector score among all candidates (fixed); `sim_pct` = percentile of `sim` among items still in the pool (recomputed each screen); percentiles via `scipy.stats.rankdata(x, method="average") / len(x)`; ties keep candidate order (stable sort). `sim` = max cosine to any seed. Items with score `None` rank with score 0.
- Seeds start as the golden set. After a screen with positives, the positive with the lowest `sim` (against seeds before the update) joins the seeds; ties → first in screen order. Unsure never seeds.
- Crops: tight = square, side `max(32, 1.25 · max(w, h))`, centred on the box; context = 244 px square centred on the box. Pixel rects rounded with `round()`. Out-of-frame areas are black (PIL crop default).
- Similarity embedding = L2-normalise(concat(L2(tight), L2(context))).
- Encoder name string: `"dinov3:dinov2-base"`. Golden library and candidates must carry the same encoder; mismatch is refused.
- Item ids: `<frame_stem>#<k>`, k = index of the detection in its frame after sorting that frame's detections by score descending, **before** the score floor is applied (ruling: keeps ids stable if the floor changes). Extra items: `<frame_stem>#x<k>`.
- Grid: chosen at first screen so tiles ≥ 160 px; stored in every row; on resume reused; refuse to continue if tiles would be < 120 px.
- Centre zoom levels: `None, 192, 128, 64` (px of the 244 context crop's centre); keys `+`/`-` and `Shift+Ctrl+=`/`Shift+Ctrl+-`; display only; recorded per row as `zoom`; on resume the last row's zoom is restored.
- Keys: `T`, `R`, `U` (toggle unsure on selection, does not end screen), `Z` (undo last screen, one level). Click toggles selection.
- Never show detector scores or coordinates in the UI or summary.
- Builder refuses sealed surveys (flight in `sealed_surveys.txt`; default `~/proj/slices/sealed_surveys.txt`). Dropped surveys (e.g. LAKE) are allowed.
- Golden sources: `split.json` side `train` only (default `~/proj/slices/split.json`), rows of `thumb_roi.csv` with `view ∈ {surface, deep}` and `status == "ok"`, never sealed flights, and never site `GRAV` (Nick, 4 December: very untypical). Site = flight name before the first `_`.
- The worktree has no `.venv`: use the main checkout's venv with the worktree first on the path. Run tests with `QT_QPA_PLATFORM=offscreen PYTHONPATH=$PWD ../symsorter/.venv/bin/python -m pytest symsorter/tests -q` from the worktree root (`/home/mor582/code/symsorter-review-session`).
- Commit after every task on branch `feat/review-session`; push at the end of each task (`git push`). Never force-push.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **Resume after a crash mid-write** (last decisions.jsonl line truncated): the session should open, warn, and ignore only the broken final line — test in Task 1.
2. **Log no longer matches the ranking** (someone edited candidates, embeddings or golden between sessions): refuse to open with a clear message, never silently continue — tests in Tasks 1 and 6.
3. **Undo straight after reopening** (undo target is a screen from the previous session): works, because undo is replayed from the log — test in Task 6.
4. **A frame missing on the laptop**: its tiles show a grey "frame not found" placeholder and can still be decided; the session never blocks — test in Task 7.
5. **Pool smaller than one screen / last short screen**: shown short, keys behave the same, session ends cleanly and writes the summary — tests in Tasks 2 and 7.

---

### Task 1: File contract

**Files:**
- Create: `symsorter/review/__init__.py` (empty), `symsorter/review/contract.py`
- Test: `symsorter/tests/test_review_contract.py`

**Interfaces:**
- Produces:
  - `CANDIDATES_SCHEMA`, `DECISIONS_SCHEMA`, `GOLDEN_SCHEMA` (strings above); `class ContractError(ValueError)`.
  - `make_id(frame_stem: str, k: int, extra: bool = False) -> str`
  - `@dataclass(frozen=True) Candidate(id: str, frame_stem: str, box: tuple[float, float, float, float], score: float | None, source: str = "detector", line: int | None = None, frame_index: int | None = None, e: float | None = None, n: float | None = None)`
  - `@dataclass(frozen=True) Candidates(flight: str, survey_id: str, detector: str, weights: str, score_floor: float, encoder: str, items: tuple[Candidate, ...], version: str = "")`
  - `candidates_version(c: Candidates) -> str` — first 16 hex of sha256 of the canonical JSON (`sort_keys=True, separators=(",", ":")`) of the file's dict without `candidates_version`.
  - `write_candidates(path: Path, c: Candidates) -> Candidates` (fills `version`, writes atomically via temp file + `os.replace`, returns the filled object); `load_candidates(path: Path) -> Candidates` (ContractError on wrong schema, duplicate ids, or stored version ≠ recomputed).
  - `save_embeddings(path: Path, ids: list[str], tight: np.ndarray, context: np.ndarray, encoder: str) -> None`; `load_embeddings(path: Path) -> tuple[list[str], np.ndarray, np.ndarray, str]`; `combined(tight: np.ndarray, context: np.ndarray) -> np.ndarray` (float32).
  - `@dataclass(frozen=True) DecisionRow(flight, cls, candidates_version, golden_version, blend: float, grid: tuple[int, int], reviewer, time: str, screen: int, key: str, shown: tuple[str, ...], positive: tuple[str, ...], unsure: tuple[str, ...], seed_added: str | None, zoom: int | None = None, undo: int | None = None)` with `to_dict()` (JSON key `"class"` for `cls`, includes `schema`) and `from_dict(d) -> DecisionRow`. For an undo row `key == "Z"`, `shown/positive/unsure == ()`, `undo == <screen>`.
  - `append_decision(path: Path, row: DecisionRow) -> None` (creates parent dir, one JSON line, flush + fsync); `load_decisions(path: Path) -> list[DecisionRow]` (missing file → `[]`; malformed **final** line → `warnings.warn` and skip; malformed earlier line or wrong schema → ContractError).

- [ ] **Step 1: Post the contract NOTE on the board** (CLAUDE.md requires it before building a format others read):

```bash
echo "$(date '+%Y-%m-%d %H:%M') [symsorter/review-session] NOTE: new file contract (spec docs/superpowers/specs/2026-12-04-review-session-design.md on feat/review-session): ~/proj/review/<flight>/candidates.json (symsorter.review_candidates/1: flight, survey_id, detector, weights, score_floor, encoder, candidates_version, items[{id '<frame_stem>#<k>', frame_stem, box px, score, source, line, frame_index, e, n}]), embeddings.npz (ids, tight, context, encoder), <class>/decisions.jsonl (symsorter.review_decisions/1, one row per screen: shown/positive/unsure ids, rejects = shown-positive-unsure, undo rows). marine_objects will read decisions.jsonl for training in its own plan." >> /home/mor582/code/board/board.md
```

- [ ] **Step 2: Write the failing tests**

```python
def test_make_id():
    assert make_id("DJI_0001", 3) == "DJI_0001#3"
    assert make_id("DJI_0001", 0, extra=True) == "DJI_0001#x0"

def test_candidates_round_trip_and_version(tmp_path):
    c = Candidates("F1", "AU/X/F1", "runC", "/w.pth", 0.2, "dinov3:dinov2-base",
                   (Candidate("a#0", "a", (1, 2, 3, 4), 0.9), Candidate("a#x0", "a", (5, 6, 7, 8), None, "human")))
    written = write_candidates(tmp_path / "candidates.json", c)
    assert len(written.version) == 16
    back = load_candidates(tmp_path / "candidates.json")
    assert back == written and back.items[1].score is None and back.items[1].source == "human"

def test_load_candidates_rejects_tampering(tmp_path):
    # edit one score in the JSON on disk -> ContractError mentioning "candidates_version"

def test_load_candidates_rejects_duplicate_ids_and_wrong_schema(tmp_path): ...

def test_embeddings_round_trip_and_combined(tmp_path):
    # save/load returns identical ids/arrays/encoder; combined() rows have unit norm and shape (n, dt+dc)

def test_decisions_append_load_and_undo_row(tmp_path):
    # append a screen row and an undo row; load returns both equal to what was appended; JSON has "class" key

def test_load_decisions_skips_truncated_final_line(tmp_path):
    # write 2 good rows + '{"schema": "symsorter.rev' ; pytest.warns(UserWarning); len == 2

def test_load_decisions_rejects_bad_middle_line(tmp_path):
    # good, garbage, good -> ContractError
```

- [ ] **Step 3: Run tests, expect FAIL** (`ModuleNotFoundError: symsorter.review`)

Run: `QT_QPA_PLATFORM=offscreen PYTHONPATH=$PWD ../symsorter/.venv/bin/python -m pytest symsorter/tests/test_review_contract.py -q`

- [ ] **Step 4: Implement `symsorter/review/contract.py`** with the interfaces above. Mirror `symsorter/slices/contract.py` style (frozen dataclasses, `ContractError`).

- [ ] **Step 5: Run tests, expect PASS**

- [ ] **Step 6: Commit and push**

```bash
git add symsorter/review symsorter/tests/test_review_contract.py
git commit -m "feat(review): file contract for candidates, embeddings and decisions"
git push
```

---

### Task 2: Ranking engine

**Files:**
- Create: `symsorter/review/engine.py`
- Test: `symsorter/tests/test_review_engine.py`

**Interfaces:**
- Consumes: `DecisionRow` from Task 1 (only in `apply`).
- Produces:
  - `BLEND = 0.8`
  - `@dataclass(frozen=True) ScreenResult(screen: int, key: str, shown: tuple[str, ...], positive: tuple[str, ...], unsure: tuple[str, ...], seed_added: str | None)`
  - `class ReviewEngine(ids: Sequence[str], scores: Sequence[float | None], emb: np.ndarray, golden: np.ndarray, tiles: int, blend: float = BLEND)` — `emb` (N×D) and `golden` (G×D) already L2-normalised; `ValueError` if G == 0, N != len(ids), tiles < 1.
  - Properties: `screen_no: int` (number of the next screen, starts 1), `remaining: int`, `done: bool`, `seeds: list[str]` (session seeds in order added), `history: list[ScreenResult]` (ended, not undone, in order).
  - `current_screen() -> list[str]` (top `tiles` of the pool by the Global Constraints rank; cached until the pool changes).
  - `end_screen(key: str, selected: Collection[str] = (), unsure: Collection[str] = ()) -> ScreenResult`
  - `undo() -> int | None` (screen number undone, or None if nothing to undo / already undone once since the last end_screen)
  - `apply(row: DecisionRow) -> None` (replay; raise `ContractError` if `row.shown` ≠ `current_screen()` or `row.screen` ≠ `screen_no`, or an undo row's `undo` ≠ last screen)

Key rules for `end_screen` (`ValueError` if `selected` or `unsure` contain ids not on the current screen, or key ∉ {"T", "R"}):

| key | selection empty | selection non-empty |
|---|---|---|
| T | positive = shown − unsure | positive = selected − unsure |
| R | positive = ∅ | positive = shown − selected − unsure |

`shown` keeps screen order; `positive`/`unsure` are in screen order too.

- [ ] **Step 1: Write the failing tests** (small synthetic pools; build `emb` from hand-made 2-D unit vectors so similarity is obvious)

```python
def test_score_only_when_blend_one():
    # blend=1.0, scores [0.1,0.9,0.5,0.7], tiles=2 -> first screen ["i1","i3"]

def test_blend_formula_matches_reference():
    # random N=200, D=8, seed 0; compute expected first screen by hand with rankdata exactly as
    # Global Constraints; assert engine.current_screen() == expected; then end_screen("T", selected=[one id])
    # and check the second screen against the reference with the new seed added

def test_none_score_ranks_as_zero(): ...

def test_keys_table():
    # one test per row of the table: T empty, T selected, R empty, R selected, each with one unsure id;
    # assert positive/unsure exactly

def test_seed_is_least_similar_positive_and_unsure_never_seeds():
    # two positives, the one with lower max cosine to golden becomes seed_added; an unsure-only screen adds no seed

def test_view_once_every_id_shown_exactly_once():
    # N=103, tiles=10: loop end_screen("R") until done; concatenated shown == permutation of ids;
    # 11 screens, last has 3 tiles; done is True; current_screen() == []

def test_selected_must_be_on_screen():
    # ValueError for an id not on the current screen

def test_undo_restores_pool_seeds_and_same_screen():
    # s1 = current_screen(); end_screen("T", selected=[s1[0]]); undo() == 1; current_screen() == s1; seeds == [];
    # second undo() is None

def test_replay_apply_rebuilds_state_and_detects_mismatch():
    # run 3 screens + undo on engine A, convert results to DecisionRows; apply them to fresh engine B ->
    # B.current_screen() == A.current_screen(); a row with a different shown list -> ContractError
```

- [ ] **Step 2: Run, expect FAIL**

Run: `QT_QPA_PLATFORM=offscreen PYTHONPATH=$PWD ../symsorter/.venv/bin/python -m pytest symsorter/tests/test_review_engine.py -q`

- [ ] **Step 3: Implement `symsorter/review/engine.py`.** Keep `maxsim` (N floats) up to date incrementally (`np.maximum(maxsim, emb @ emb[new])`); for undo keep a snapshot of the previous `maxsim`, pool mask and seed list from before the last screen. Ranking per screen:

```python
pool = np.flatnonzero(self._in_pool)                  # candidate order
r = self._blend * self._score_pct[pool] + (1 - self._blend) * rankdata(self._maxsim[pool], method="average") / len(pool)
screen = pool[np.argsort(-r, kind="stable")[: self._tiles]]
```

`_score_pct = rankdata(scores_with_none_as_0, method="average") / N`, computed once.

- [ ] **Step 4: Run, expect PASS**

- [ ] **Step 5: Commit and push** (`feat(review): ranking engine with view-once screens, seeds and undo`)

---

### Task 3: Crops and encoder

**Files:**
- Create: `symsorter/review/crops.py`, `symsorter/review/encode.py`
- Test: `symsorter/tests/test_review_crops.py`

**Interfaces:**
- Produces:
  - `CONTEXT_PX = 244`, `TIGHT_MARGIN = 1.25`, `TIGHT_MIN = 32`, `ZOOM_LEVELS = (None, 192, 128, 64)`
  - `tight_rect(box) -> tuple[int, int, int, int]`, `context_rect(box) -> tuple[int, int, int, int]` (left, top, right, bottom)
  - `zoom_rect(level: int | None, size: int = CONTEXT_PX) -> tuple[int, int, int, int]` — centre square of the context crop (`None` → whole crop)
  - `crop_pair(img: PIL.Image.Image, box) -> tuple[PIL.Image.Image, PIL.Image.Image]` (tight, context; RGB)
  - `class Encoder(Protocol)`: `name: str`; `__call__(images: list[PIL.Image.Image]) -> np.ndarray` (n×D float32, L2-normalised)
  - `class DinoEncoder` (`name = "dinov3:dinov2-base"`, `__init__(device: str | None = None, batch: int = 256)`; uses `load_dinov3_model("dinov2-base", device)`, CLS token, fp16 autocast on CUDA, normalised).
  - `encode_frames_chunked(groups: list[tuple[Path, list[tuple[str, tuple]]]], encoder: Encoder, work_dir: Path, chunk_frames: int = 100) -> tuple[list[str], np.ndarray, np.ndarray]` — groups = (frame path, [(id, box), ...]); writes `work_dir/chunk_XXXX.npz` (`ids`, `tight`, `context`) per chunk of frames, skips chunks already on disk (resume after a GPU drop), returns ids/tight/context in group order. A missing or unreadable frame raises `FileNotFoundError` naming it.

- [ ] **Step 1: Write the failing tests**

```python
def test_tight_rect_uses_margin_and_minimum():
    assert tight_rect((100, 100, 140, 120)) == (95, 85, 145, 135)      # side 50
    assert tight_rect((100, 100, 110, 110)) == (89, 89, 121, 121)      # min 32

def test_context_rect_is_244_centred():
    assert context_rect((100, 100, 140, 120)) == (-2, -12, 242, 232)

def test_zoom_rect_levels():
    assert zoom_rect(None) == (0, 0, 244, 244)
    assert zoom_rect(64) == (90, 90, 154, 154)

def test_crop_pair_sizes_and_black_padding():
    # 300x200 white image, box near the corner: context is 244x244 with black where outside the frame

class FakeEncoder:
    name = "fake"
    def __init__(self): self.calls = 0
    def __call__(self, images):
        self.calls += 1
        x = np.array([[np.asarray(i).mean(), i.width, 1.0] for i in images], np.float32)
        return x / np.linalg.norm(x, axis=1, keepdims=True)

def test_encode_frames_chunked_resumes(tmp_path):
    # 3 small frames, chunk_frames=2 -> 2 chunk files; delete the second, rerun -> encoder called only for the
    # missing chunk (count calls), outputs identical and in group order

def test_encode_frames_chunked_missing_frame_names_it(tmp_path): ...
```

- [ ] **Step 2: Run, expect FAIL**
- [ ] **Step 3: Implement** both modules. `DinoEncoder` is not unit-tested (needs weights/GPU); it is exercised in Task 9.
- [ ] **Step 4: Run, expect PASS**
- [ ] **Step 5: Commit and push** (`feat(review): crop geometry, zoom levels and chunked encoder`)

---

### Task 4: Golden library

**Files:**
- Create: `symsorter/review/golden.py`
- Modify: `symsorter/cli.py` (two commands)
- Test: `symsorter/tests/test_review_golden.py`

**Interfaces:**
- Consumes: `crop_pair`, `Encoder`, `GOLDEN_SCHEMA`, `combined`, `save_embeddings`/`load_embeddings`; `SurveyLists`, `read_id_list`, `flights_from_ids` (`symsorter/outline/survey_lists.py`); `FrameResolver` (`symsorter/outline/frames.py`).
- Produces:
  - `shortlist(thumb_roi: Path, split_json: Path, sealed: Path, survey_roots: list[Path], out_dir: Path, encoder: Encoder, k: int = 12, side: str = "train", exclude_sites: Collection[str] = ("GRAV",)) -> dict` — returns counts `{"rows", "used", "frame_missing", "selected"}`; writes `out_dir/thumbs/<id>.jpg` (context crop), `out_dir/shortlist.json` (`{encoder, items: [{id, thumb, flight, frame_stem, box, view, reason}]}`), `out_dir/embeddings.npz` (all used rows), `out_dir/classes.yaml` (one class `golden`, class_id 1, keystroke "1"). `id = <frame_stem>#g<row index>`.
  - `finalise(shortlist_dir: Path, out_root: Path, cls: str = "turtle") -> Path` — reads `shortlist_dir/classifications.json` (SymSorter COCO: `images[].file_name`, `annotations[].image_id/category_id`, `categories[].name`); picks = thumbs annotated with category `golden`; `ValueError` if none; `warnings.warn` if outside 6–10; writes `out_root/<cls>/v<N>/` (N = next free from 1) with `manifest.json` (`{schema, version: "v<N>", class, encoder, items: [...from shortlist]}`), `thumbs/`, `embeddings.npz` (picks only). Returns the version dir.
  - `@dataclass(frozen=True) Golden(version: str, cls: str, encoder: str, ids: tuple[str, ...], emb: np.ndarray, thumbs: tuple[Path, ...])`; `load_golden(version_dir: Path) -> Golden` (ContractError on wrong schema or ids ≠ embeddings ids).
  - CLI: `symsorter review-golden-shortlist --thumb-roi P --out DIR [--split ~/proj/slices/split.json] [--sealed ~/proj/slices/sealed_surveys.txt] [--survey-root P ...] [--k 12] [--exclude-site GRAV ...]` (default excludes GRAV); `symsorter review-golden-finalise SHORTLIST_DIR --out-root DIR [--class turtle]`.

Selection rule (ruling: spec's coverage check, automated only where data exists; sand/seagrass and glint are judged by Nick in the grid): KMeans(`k`, `n_init=10`, `random_state=0`) on `combined` embeddings, take the item nearest each centre (`reason "cluster <i>"`); then for each group — `view=surface`, `view=deep`, each site (flight name before the first `_`), and `small` (longer box side ≤ 25th percentile) — if no selected item is in the group, add the group member nearest that group's mean embedding (`reason "coverage <group>"`).

- [ ] **Step 1: Write the failing tests** (tiny synthetic surveys: write 3–4 small JPG frames under `roots/<flight>/images/`, a thumb_roi.csv with surface/deep rows for train, val and sealed flights, a split.json, a sealed list; use `FakeEncoder` from Task 3's test module)

```python
def test_shortlist_uses_train_side_only_and_skips_sealed(tmp_path):
    # counts["used"] == number of train, non-sealed, status ok rows; no val/sealed flight in shortlist.json

def test_shortlist_excludes_grav_by_default(tmp_path):
    # a train-side GRAV_... flight contributes no rows; with exclude_sites=() it does

def test_shortlist_coverage_adds_missing_groups(tmp_path):
    # k=1 -> at least one surface and one deep item selected, reasons include "coverage"

def test_shortlist_counts_missing_frames(tmp_path): ...

def test_finalise_writes_next_version_and_load_golden_round_trips(tmp_path):
    # write classifications.json picking 2 thumbs as "golden" -> v1 (warns: outside 6-10); again -> v2;
    # load_golden(v1).ids == the two picks, emb unit-norm, thumbs exist

def test_finalise_refuses_no_picks(tmp_path): ...
```

- [ ] **Step 2: Run, expect FAIL**
- [ ] **Step 3: Implement `golden.py` and the two CLI commands** (CLI constructs `DinoEncoder()`; keep logic in `golden.py`).
- [ ] **Step 4: Run, expect PASS**
- [ ] **Step 5: Commit and push** (`feat(review): golden library shortlist and finalise`)

---

### Task 5: Candidate builder

**Files:**
- Create: `symsorter/review/build.py`
- Modify: `symsorter/cli.py` (one command)
- Test: `symsorter/tests/test_review_build.py`

**Interfaces:**
- Consumes: Task 1 contract, Task 3 `encode_frames_chunked` / `Encoder`, `SurveyLists`.
- Produces:
  - `read_detections(path: Path, floor: float) -> list[tuple[Path, list[Candidate]]]` — `lake_dets_*.jsonl` format: one line per frame `{"frame": "<path>", "dets": [[x1, y1, x2, y2, score], ...]}`; ids per Global Constraints (k before the floor); frames with no kept dets are omitted.
  - `read_extras(path: Path) -> list[tuple[Path, list[Candidate]]]` — JSONL `{"frame": "<path>", "box": [x1, y1, x2, y2], "source": "<label>"}`; score `None`; ids `make_id(stem, k, extra=True)`.
  - `build_flight(dets: Path, out_dir: Path, flight: str, encoder: Encoder, *, sealed: Path, survey_id: str | None = None, floor: float = 0.2, detector: str = "", weights: str = "", extras: Path | None = None, new_version: bool = False) -> Candidates`
  - CLI: `symsorter review-build DETS --flight F --out DIR [--survey-id S] [--floor 0.2] [--sealed ~/proj/slices/sealed_surveys.txt] [--extras P] [--detector NAME] [--weights P] [--new-version]` — prints item count, frames, and output paths.

Behaviour:
- `ValueError("… is sealed …")` if `SurveyLists.from_files(sealed, None, strict=True)` gives `sealed` for `flight`.
- If any `out_dir/*/decisions.jsonl` exists: without `new_version` raise `FileExistsError` naming it; with `new_version` move `candidates.json`, `embeddings.npz` and every class folder into `out_dir/old_v<N>/` (N = next free from 1) first. (Ruling: archiving keeps the spec's "frozen candidates, new session" rule with a single live `candidates.json`; it replaces the spec's `candidates.v<N>.json` naming. Cost if wrong: a rename in one function.)
- Encoding chunks go to `out_dir/_work/` and are kept (resume); `embeddings.npz` ids are in candidate order.

- [ ] **Step 1: Write the failing tests** (synthetic frames + dets file; `FakeEncoder`)

```python
def test_read_detections_ids_sorted_before_floor(tmp_path):
    # dets scores [0.1, 0.9, 0.5] in file order, floor 0.2 -> ids ["f#0" (0.9), "f#1" (0.5)]

def test_build_flight_writes_contract_files(tmp_path):
    # load_candidates/load_embeddings round trip; embeddings ids == candidate ids; encoder == "fake"

def test_build_refuses_sealed_flight(tmp_path): ...

def test_build_allows_dropped_flight(tmp_path):
    # flight only on a dropped list (not passed as sealed) builds fine

def test_build_refuses_overwrite_when_decisions_exist_and_archives_with_new_version(tmp_path): ...

def test_build_extras_have_no_score_and_source(tmp_path): ...
```

- [ ] **Step 2: Run, expect FAIL**
- [ ] **Step 3: Implement `build.py` and the CLI command**
- [ ] **Step 4: Run, expect PASS**
- [ ] **Step 5: Commit and push** (`feat(review): review-build command for per-flight candidates`)

---

### Task 6: Review session

**Files:**
- Create: `symsorter/review/session.py`
- Test: `symsorter/tests/test_review_session.py`

**Interfaces:**
- Consumes: Tasks 1, 2, 4 (`load_golden`, `Golden`); `LocalSettings`, `validate_local` from `symsorter/slices/session.py`; `FrameResolver`.
- Produces:
  - `REVIEW_LOCAL = "review.local.json"`; `load_review_local(root: Path) -> LocalSettings | None`; `save_review_local(root: Path, s: LocalSettings) -> None` (same JSON shape as `project.local.json`; `root` = the folder holding flight folders).
  - `class ReviewSession(flight_dir: Path, cls: str, golden_dir: Path, local: LocalSettings, tiles_for: Callable[[], tuple[int, int]] | None = None)`:
    - loads candidates, embeddings (ids must equal candidate ids in order, else ContractError), golden; `ValueError` if encoders differ;
    - reads `flight_dir/<cls>/decisions.jsonl`; if rows exist: first row's `candidates_version` and `golden_version` must match (ContractError "candidates changed since this session started" / "golden library changed…"), `grid` comes from the first row; otherwise `grid` is set on the first `end_screen` from `tiles_for()` (ValueError if `tiles_for` is None and there are no rows);
    - replays rows into a `ReviewEngine` (`tiles = cols * rows`); restores `zoom` from the last screen row.
  - Attributes/methods: `grid: tuple[int, int] | None`, `zoom: int | None` (settable), `golden: Golden`, `engine: ReviewEngine`, `set_grid(grid)` (only before the first screen), `current_screen() -> list[Candidate]`, `end_screen(key, selected: Collection[str] = (), unsure: Collection[str] = ()) -> DecisionRow` (builds the row with `time` = local ISO seconds, `reviewer` from settings, current `zoom`, appends it, returns it), `undo() -> bool` (appends an undo row when the engine undid a screen), `done: bool`, `seed_candidates() -> list[Candidate]`, `frame_path(c: Candidate) -> Path | None`, `write_summary() -> dict`.
  - Summary (`flight_dir/<cls>/summary.json`, no scores, no coordinates): `{flight, class, reviewer, candidates_version, golden_version, tiles_shown, positives, unsure, rejects, screens, seeds_used, positives_last_10pct, median_seconds_per_screen, by_source: {source: {shown, positives, unsure}}}`. `positives_last_10pct` = positives on the last `ceil(0.1 · screens)` non-undone screens; seconds per screen from consecutive row times.

- [ ] **Step 1: Write the failing tests** (helper `make_flight(tmp_path, n)` builds candidates.json + embeddings.npz + a golden v1 with the contract writers; random unit vectors, seed 0)

```python
def test_new_session_needs_grid_then_writes_rows(tmp_path):
    # tiles_for=lambda: (4, 3); end_screen("R") -> row.grid == (4, 3), len(row.shown) == 12; file has 1 line

def test_resume_gives_same_next_screen_and_zoom(tmp_path):
    # A: 2 screens with zoom 128; reopen B -> B.current_screen() == A.current_screen(); B.zoom == 128; B.grid == (4, 3)

def test_undo_after_reopen(tmp_path):
    # end a screen, reopen, undo() is True, the undone screen comes back, log ends with an undo row

def test_refuses_changed_candidates(tmp_path):
    # rewrite candidates.json with one more item after a screen -> ContractError "candidates changed"

def test_refuses_changed_golden_and_encoder_mismatch(tmp_path): ...

def test_summary_counts_and_by_source(tmp_path):
    # finish a 30-item flight with tiles 12 (screens 3) using a mix of keys; summary numbers add up:
    # positives + unsure + rejects == tiles_shown == 30; by_source split includes an extra "human" item
```

- [ ] **Step 2: Run, expect FAIL**
- [ ] **Step 3: Implement `session.py`**
- [ ] **Step 4: Run, expect PASS**
- [ ] **Step 5: Commit and push** (`feat(review): review session binding files, engine and golden library`)

---

### Task 7: Review window

**Files:**
- Create: `symsorter/ui/review_window.py`
- Modify: `symsorter/ui/menus.py` (File menu action `Open &Review Session…` after the slice project action), `symsorter/image_browser.py` (`open_review_session(self, flight_dir=None)` like `open_slice_project`)
- Test: `symsorter/tests/test_review_window.py`

**Interfaces:**
- Consumes: `ReviewSession`, `ZOOM_LEVELS`, `context_rect`, `zoom_rect`, `load_review_local`/`save_review_local`.
- Produces:
  - `MIN_TILE_NEW = 160`, `MIN_TILE_RESUME = 120`
  - `grid_for(width: int, height: int, min_tile: int = MIN_TILE_NEW) -> tuple[int, int]` (pure function: `cols = max(1, width // min_tile)`, `rows = max(1, height // min_tile)`)
  - `fits(grid: tuple[int, int], width: int, height: int, min_tile: int = MIN_TILE_RESUME) -> bool`
  - `class ReviewWindow(QDialog)(session: ReviewSession, parent=None, *, load_async: bool = True)` — grid area of `QLabel` tiles (no scroll area), golden strip on top (golden thumbs left, session seed thumbs right; the strip may scroll horizontally, the grid never does), header line `"<flight> · <class> · screen N · pool left M · turtles P"` (no scores). Methods used by tests: `show_screen()`, `toggle(tile_index: int)`, `selected_ids() -> set[str]`, `unsure_ids() -> set[str]`, `grid_area_size() -> QSize`.
  - `open_review_session_dialog(parent, flight_dir: Path | None = None, cls: str = "turtle", golden_dir: Path | None = None) -> ReviewWindow | None` — asks for the flight folder if None; golden dir defaults to the newest `v<N>` under `flight_dir.parent / "golden" / cls`; first run asks for survey roots + reviewer (reuse `_ask_settings` from `symsorter/ui/slice_review.py`) and saves `review.local.json` in `flight_dir.parent`; errors → `QMessageBox.warning`, returns None.

Behaviour:
- Click toggles selection (highlight border); `U` toggles unsure on the selected tiles (shown with "?"), then clears the selection; `T`/`R` call `session.end_screen` and show the next screen; `Z` calls `session.undo()`; `+`/`-` and `Shift+Ctrl+=`/`Shift+Ctrl+-` step through `ZOOM_LEVELS` (applies to all tiles immediately, stored in `session.zoom`).
- New session: grid from `grid_for(grid_area_size())` via `tiles_for`. Resume: if `not fits(session.grid, …)`, show a message ("This session uses a C×R grid; this screen is too small for it. Use a larger display.") and disable the keys.
- Tile image: context crop of the frame from `session.frame_path(c)`, then the zoom rect, scaled to the tile, box outline drawn. Missing frame → grey tile with "frame not found" text; the tile can still be selected and decided.
- Images load in a `QThreadPool` worker like `SliceReviewDialog._Load`; `load_async=False` loads synchronously (tests).
- When `session.done`: write the summary and show it in the window (counts only).

- [ ] **Step 1: Write the failing tests** (`qapp` fixture; flight from Task 6's `make_flight` with tiny frames under a survey root so crops load; `load_async=False`)

```python
def test_grid_for_and_fits():
    assert grid_for(1300, 700) == (8, 4)
    assert fits((8, 4), 1000, 500) is True        # 125 px tiles
    assert fits((8, 4), 900, 400) is False

def test_keys_end_screens_and_write_log(qapp, tmp_path):
    # show; toggle(0); key T -> log row positive == [first id]; key R -> next row positive == []

def test_unsure_and_reverse_reject(qapp, tmp_path):
    # toggle 0,1; U -> both unsure; toggle 2; R -> positive == shown minus {2} minus unsure

def test_undo_key(qapp, tmp_path): ...

def test_zoom_keys_cycle_and_persist(qapp, tmp_path):
    # '+' three times -> session.zoom == 64; '+' again stays 64; '-' -> 128; the next row records zoom 128

def test_missing_frame_tile_is_placeholder_and_decidable(qapp, tmp_path): ...

def test_resume_on_too_small_display_blocks_keys(qapp, tmp_path): ...

def test_session_runs_to_end_and_shows_summary(qapp, tmp_path):
    # 25 items, grid forced to (4, 2): press R until done; summary.json exists; window text contains "screens"
```

- [ ] **Step 2: Run, expect FAIL**
- [ ] **Step 3: Implement the window, the menu action and `open_review_session`**
- [ ] **Step 4: Run the full suite, expect PASS** (`QT_QPA_PLATFORM=offscreen PYTHONPATH=$PWD ../symsorter/.venv/bin/python -m pytest symsorter/tests -q`)
- [ ] **Step 5: Commit and push** (`feat(review): Review session window with T/R/U/Z keys, golden strip and centre zoom`)

---

### Task 8: Sync script and README

**Files:**
- Create: `scripts/review-sync`
- Modify: `README.md` (section "Review session (view-once)")
- Test: `symsorter/tests/test_review_sync.py`

**Interfaces:**
- `scripts/review-sync pull|push|both`, env `REVIEW_HOST` (default `deepthinker`), `REVIEW_REMOTE` (default `proj/review`), `REVIEW_DIR` (default `~/review`). Copy the structure of `scripts/slices-sync` (rsync `-azm --itemize-changes`, include/exclude lists).
  - pull: `candidates.json`, `embeddings.npz`, `golden/**/manifest.json`, `golden/**/embeddings.npz`, `golden/**/thumbs/*.jpg`, `golden/**/shortlist.json`, `golden/**/classes.yaml`.
  - push: `*/decisions.jsonl`, `*/summary.json`, `golden/*/shortlist_v*/classifications.json`.
  - Never `_work/`, never `old_v*/`.

- [ ] **Step 1: Write the failing test** — run the script with `RSYNC_DRYRUN_ECHO=1` (the script prints the rsync argv instead of running it when this env var is set); assert pull argv includes `--include=candidates.json` and excludes `_work/`, push argv includes `--include=decisions.jsonl` and `--include=classifications.json`.
- [ ] **Step 2: Run, expect FAIL**
- [ ] **Step 3: Write the script** (executable) **and the README section** (what each command does, on which machine, the keys, and the sync step)
- [ ] **Step 4: Run, expect PASS**
- [ ] **Step 5: Commit and push** (`feat(review): review-sync script and README`)

---

### Task 9: Simulation command and LAKE dry run

**Files:**
- Create: `symsorter/review/simulate.py`
- Modify: `symsorter/cli.py` (`review-simulate`)
- Test: `symsorter/tests/test_review_simulate.py`

**Interfaces:**
- Consumes: Tasks 1, 2, 4.
- Produces:
  - `simulate(engine: ReviewEngine, truth: Mapping[str, str]) -> dict` — `truth` maps turtle ids to an animal id; perfect reviewer: every screen ends with `T` and `selected` = truth ids on it (or `R` with nothing selected when there are none). Returns `{"screens", "looks": {50: s, 80: s, 95: s, 100: s}, "animals": {...}}` (screen at which that % of looks / animals was first reached).
  - CLI: `symsorter review-simulate FLIGHT_DIR --golden GOLDEN_VERSION_DIR --truth TRUTH.json [--tiles 48]` (truth JSON: `{id: animal}`), prints the milestones as JSON. Writes nothing into the flight folder.

- [ ] **Step 1: Write the failing test** — tiny engine where truth ids are the top-scored items: milestones equal hand-computed screens; an empty truth raises ValueError.
- [ ] **Step 2: Run, expect FAIL**
- [ ] **Step 3: Implement**
- [ ] **Step 4: Run, expect PASS; commit and push** (`feat(review): review-simulate for perfect-reviewer dry runs`)
- [ ] **Step 5: LAKE dry run on deepthinker** (needs the GPU: check `nvidia-smi -L` shows the 4090 first; if it is missing, record BLOCKED on the board and stop this step):

```bash
cd /home/mor582/code/symsorter-review-session
PYTHONPATH=$PWD ../symsorter/.venv/bin/python -m symsorter.cli review-build ~/proj/train/2026-12-03-r03c/lake_dets_c.jsonl \
  --flight LAKE_20230502T1441 --survey-id AU/LAKE/LAKE_20230502T1441 --out ~/proj/review/LAKE_20230502T1441 \
  --detector run_c --weights ~/proj/train/2026-12-03-r03c/run_c/checkpoint_best_total.pth
```

Then write a dry-run golden library from LAKE's own turtles exactly as `~/proj/review_chase_test/blend.py` picks its seeds (KMeans k=5, `random_state=0`, nearest item per centre, on the combined embeddings of the turtle items) into `~/proj/review/dryrun_golden/turtle/v1/` with the contract writers, and a truth file mapping LAKE turtle candidate ids to animals from `~/proj/review_chase_test/data/pool.parquet` (match by frame stem and box; run with `~/miniconda3/envs/turtle/bin/python`). Scratch scripts go in `~/proj/review/dryrun/`, not the repo. Then:

```bash
PYTHONPATH=$PWD ../symsorter/.venv/bin/python -m symsorter.cli review-simulate ~/proj/review/LAKE_20230502T1441 \
  --golden ~/proj/review/dryrun_golden/turtle/v1 --truth ~/proj/review/dryrun/truth.json --tiles 48
```

Expected: animals 50/80/95 close to `blend.py`'s 80/20 row (12 / 40 / 123); small differences from crop rounding or encoder precision are acceptable (within ~10%); record the numbers.

- [ ] **Step 6: Board DONE** with branch `feat/review-session`, the dry-run numbers, and what Nick should check in the GUI: build a golden shortlist and pick 6–10 (`review-golden-shortlist` → SymSorter grid → `review-golden-finalise`), `scripts/review-sync pull`, File > Open Review Session… on `LAKE_20230502T1441`: screen size, T/R/U/Z, zoom, strip, undo, resume.
