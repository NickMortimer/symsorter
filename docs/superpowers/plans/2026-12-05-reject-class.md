# Reject Golden Class Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `reject` a golden class you can sort by, with its own references and logged seeds, while reject marks stay plain rejects in the log.

**Architecture:** A reserved golden class `reject` loads as ordinary references (label `reject`). The engine adds a `reject` seed per commit from the outright-rejected shown tiles. The window's brush slots carry (label, reference), so X swaps both and R keeps the sort. Golden data for reject v1 is built on deepthinker from Nick's non-animal sorted boxes; `waves` and `boat` are retired.

**Tech Stack:** Python, numpy, PySide6, pytest (`QT_QPA_PLATFORM=offscreen`).

**Spec:** `docs/superpowers/specs/2026-12-05-reject-class-design.md`

Worktree `/home/mor582/code/symsorter-review-session`, branch `feat/review-session`, base 8a7ad08.
Python: `/home/mor582/code/symsorter/.venv/bin/python`. Full suite: `QT_QPA_PLATFORM=offscreen <python> -m pytest -q symsorter/tests` (683 passed at base).

## Global Constraints

- Reserved names: golden class `"reject"`, label `"reject"`; constant `REJECT_CLASS = "reject"` in `symsorter/review/references.py`.
- `decisions.jsonl` schema stays `symsorter.review_decisions/2`; the only new content is the key `"reject"` in `seeds_added`. `labels` never contains `"reject"`.
- No golden item from LAKE, GRAV or sealed surveys (memory: sealed-surveys; never open sealed folders).
- Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Push once at the end; post the board NOTE before pushing Task 2.

## Review Focus

1. Replay of a log started before `reject` existed (no reject references) must still match: no `reject` key appears in `seeds_added`. → Task 2 test `test_no_reject_seed_without_reject_refs`.
2. A screen where every rejected tile belongs to a group with a ✕ (fate "stays") adds no reject seed. → Task 2 test `test_reject_seed_skips_x_groups_and_unsure`.
3. Replaying a row with a reject seed reproduces it (apply() compares `seeds_added`). → Task 2 test `test_reject_seed_replays`.
4. R then A on a turtle screen auto-commits and the next screen is still ranked by the turtle reference. → Task 3 test `test_r_keeps_sort_and_next_screen_stays_on_turtle`.
5. Resume a flight whose log has reject seeds: the brush opens at the active reference, and seeds come back via replay. → Task 3 test `test_resume_with_reject_reference_active_opens_reject_brush`.

---

### Task 1: Reserve the `reject` class in the reference loader

**Files:**
- Modify: `symsorter/review/references.py` (add `REJECT_CLASS`, `is_reject(ref)`, checks in `load_references`)
- Test: `symsorter/tests/test_review_references.py`

**Interfaces:**
- Produces: `REJECT_CLASS: str = "reject"`; `is_reject(ref: Reference) -> bool` (`ref.cls == REJECT_CLASS`). `load_references` raises `ValueError` naming the class and label when an item labelled `"reject"` is outside class `reject`, or an item in class `reject` has a label other than `"reject"`. Classes still sort with turtle first; reject sorts with the rest by name.

- [ ] **Step 1: Write the failing tests** (use `make_lib` from `review_fixtures`)

```python
def test_reject_class_loads_with_label_reject(tmp_path):
    make_lib(tmp_path, "turtle", "v1", [{"label": "turtle_deep"}], encoder=ENC, seed=1)
    make_lib(tmp_path, "reject", "v1", [{}, {}], encoder=ENC, seed=2)
    refs, used = load_references(tmp_path / "golden")
    rej = [r for r in refs if is_reject(r)]
    assert [r.label for r in rej] == ["reject", "reject"] and used["reject"] == "v1"

def test_reject_label_outside_reject_class_is_refused(tmp_path):
    make_lib(tmp_path, "waves", "v1", [{"label": "reject"}], encoder=ENC, seed=1)
    with pytest.raises(ValueError, match="reject"):
        load_references(tmp_path / "golden")

def test_other_label_inside_reject_class_is_refused(tmp_path):
    make_lib(tmp_path, "reject", "v1", [{"label": "waves"}], encoder=ENC, seed=1)
    with pytest.raises(ValueError, match="reject"):
        load_references(tmp_path / "golden")
```
(Check `make_lib`'s signature/ENC import in `review_fixtures.py`; adjust the root argument to match how existing reference tests call it.)

- [ ] **Step 2: Run, expect FAIL** (`ImportError: is_reject`). `<python> -m pytest -q symsorter/tests/test_review_references.py`
- [ ] **Step 3: Implement** the constant, `is_reject`, and the two checks inside the per-class loop of `load_references`.
- [ ] **Step 4: Run the file, expect PASS.**
- [ ] **Step 5: Commit** `feat(review): reserve the golden class "reject"`

### Task 2: Engine adds a `reject` seed per commit

**Files:**
- Modify: `symsorter/review/engine.py` (`commit`, around the `seeds_added` loop, ~line 296)
- Test: `symsorter/tests/test_review_engine.py`

**Interfaces:**
- Consumes: `REJECT_CLASS` (Task 1).
- Produces: `ScreenResult.seeds_added` may hold `REJECT_CLASS -> candidate id`; `engine.seeds[REJECT_CLASS]` accumulates like any label. `commit(labels, ...)` raises `ValueError("'reject' is not a stamp label ...")` if any label value is `REJECT_CLASS`.

Rule: only when `REJECT_CLASS in self._label_sim` (some reference has label `reject`). Candidates = shown tiles `k` whose fate in the loop was `REJECTED` (not labelled, not unsure, no ✕ in its group). If any, seed = the one with the lowest `max(_label_sim["reject"][k], _seed_sim["reject"][k])` — the same argmin rule stamps use (factor the stamp rule into a helper `_least_like(label, ks) -> int` and use it for both). Seed bookkeeping (snapshot, `_seed_sim`, `_seeds`) is the existing loop over `seeds_added`; nothing else changes.

- [ ] **Step 1: Write the failing tests** (pattern of `test_seed_per_label_and_unsure_never_seeds`; `ref(id, label, emb=...)` from fixtures, with `cls="reject"` if `ref` takes a class — check the fixture and add a `cls` keyword if missing)

```python
def test_reject_seed_is_least_like_reject_refs():
    # reject ref along x; c1 (sim .5) is less like it than c0 (sim 1) -> seed c1
    emb = np.stack([_vec(1), _vec(1, 0, np.sqrt(3)), _vec(0, 1), _vec(0, 0, 0, 1)])
    refs = [ref("t", "turtle_deep", emb=_vec(0, 1)), ref("r", "reject", emb=_vec(1))]
    e = engine(scores=[0.9, 0.8, 0.7, 0.6], refs=refs, tiles=4, emb=emb)
    r = e.commit({"c2": "turtle_deep"}, unsure=["c3"])
    assert r.seeds_added == {"turtle_deep": "c2", "reject": "c1"}
    assert e.seeds["reject"] == ["c1"]

def test_no_reject_seed_without_reject_refs():
    e = engine(scores=[0.9, 0.8], refs=[ref("t", "turtle_deep")], tiles=2)
    assert "reject" not in e.commit({}).seeds_added

def test_reject_seed_skips_x_groups_and_unsure():
    # c0 (group g, mate c2 ✕'d) stays in the queue; c1 unsure: nothing rejected outright
    e = engine(groups=["g", "h", "g"], scores=[0.9, 0.8, 0.1], tiles=2,
               refs=[ref("t", "turtle_deep"), ref("r", "reject")])
    assert e.current_screen() == ["c0", "c1"]
    r = e.commit({}, unsure=["c1"], single_rejects=["c2"])
    assert "reject" not in r.seeds_added

def test_reject_is_not_a_stamp_label():
    e = engine(scores=[0.9], refs=[ref("r", "reject")], tiles=1)
    with pytest.raises(ValueError, match="reject"):
        e.commit({"c0": "reject"})

def test_reject_seed_replays():
    # drive two screens with a reject ref present, log rows with _row(), replay on a fresh engine
    # with the same refs via apply(); the replayed seeds equal the logged ones (no ContractError)
```

- [ ] **Step 2: Run, expect FAIL** (`seeds_added` lacks `reject`). `<python> -m pytest -q symsorter/tests/test_review_engine.py -k reject`
- [ ] **Step 3: Implement** `_least_like` and the reject seed + label guard in `commit`.
- [ ] **Step 4: Run engine, session and simulate test files, expect PASS** (`test_review_engine.py test_review_session.py test_review_simulate.py`).
- [ ] **Step 5: Board NOTE, then commit.** Append:
  `<date> [symsorter/review-session] NOTE: review golden class "reject" is reserved (label "reject"; waves/boat fold into it). decisions.jsonl seeds_added may now hold key "reject" (a rejected tile used as a sort seed); labels never hold "reject"; rejected groups are logged exactly as before.`
  Commit `feat(review): rejected tiles seed the reject sort`.

### Task 3: Brush slots carry their reference; reject references give the reject brush

**Files:**
- Modify: `symsorter/review/brush.py` (`Brush`), `symsorter/ui/review_window.py` (`_brushes`, `_brush_to_ref`, `swap_brush`, `reject_brush`, `select_ref`, `_undo`; drop `_ref_for_label`; HELP), `README.md` (brush paragraph, keys table, golden section: reject class)
- Test: `symsorter/tests/test_review_brush.py`, `symsorter/tests/test_review_window.py`

**Interfaces:**
- Consumes: `is_reject` (Task 1).
- Produces: `Brush(label: str, ref: str)`; attributes `current`, `previous` (labels, as now, `REJECT` for reject), `current_ref: str`, `previous_ref: Optional[str]`; `pick(label, ref)` (old slot becomes previous only if label or ref changed); `reject(ref)` = `pick(REJECT, ref)`; `swap()` swaps both pairs. Window helper `_brush_label(ref) -> str` = `REJECT` if `is_reject(ref)` else `ref.label`.

Window rules: `select_ref`/popup pick → `pick(_brush_label(ref), ref.id)`; R → `reject(active ref id)` (no re-rank); X → `swap()`, then if `current_ref != active` select + `_activate` it (as today); open/resume/Z → `Brush(_brush_label(active), active.id)` / `pick(...)`. The reference cell's caption is the brush name; with a reject reference active the bottom band is red and reads "reject".

- [ ] **Step 1: Update `test_review_brush.py`** for the new constructor (`Brush("turtle_deep", "d")`), add `test_swap_swaps_refs_too` and `test_pick_same_label_other_ref_moves_to_previous`.
- [ ] **Step 2: Window tests** — add a `reject` library to a variant of `flight()` (`make_lib(tmp_path, "reject", "v1", [{}, {}], encoder=ENC, seed=7)`, keep waves for the existing tests) and write:

```python
def test_reject_reference_gives_reject_brush_and_reranks(qapp, tmp_path):
    # pick a reject ref on an unmarked screen: brush == (REJECT, "turtle_deep"), screen re-ranked,
    # cell(w)[2] == "reject"; a click marks the tile reject (w.rejects()), never a stamp

def test_r_keeps_sort_and_next_screen_stays_on_turtle(qapp, tmp_path):
    # stamp tile 0 turtle_deep, R, A -> auto-commit (call w._auto_commit() or wait AUTO_COMMIT_MS);
    # s.active_ref().label == "turtle_deep" and the logged row's active_ref is the turtle ref

def test_x_toggles_between_reject_hunt_and_turtle(qapp, tmp_path):
    # pick reject ref, mark a tile, X -> turtle ref active, brush turtle_deep, screen unchanged;
    # X again -> reject ref active, brush REJECT

def test_resume_with_reject_reference_active_opens_reject_brush(qapp, tmp_path):
    # commit a screen while a reject ref is active (rows(fd)[-1].seeds_added has "reject"),
    # close, reopen a ReviewSession on the same folder: w.brush()[0] == REJECT
```
  Update `test_x_to_reject_keeps_the_reference` only if its expectations change (they should not).
- [ ] **Step 3: Run, expect FAIL.** `<python> -m pytest -q symsorter/tests/test_review_brush.py symsorter/tests/test_review_window.py -k "brush or reject or x_"`
- [ ] **Step 4: Implement** the `Brush` change and window rules; update HELP ("pick a reject thumb to hunt rejects") and README.
- [ ] **Step 5: Full suite, expect all pass.**
- [ ] **Step 6: Commit** `feat(review): brush slots carry their reference; reject references hunt rejects`.

### Task 4: Reject golden v1 on deepthinker; retire waves and boat

Ops, not repo code. Work in `~/proj/review/golden_build/`.

- [ ] **Step 1: Encode the missing kinds** with the existing script (it filters train+val, no LAKE/GRAV/sealed):
  `cd ~/proj/review/golden_build && for c in benthic ocean beach; do PYTHONPATH=/home/mor582/code/symsorter-review-session <python> build_golden_class.py $c encode 800; done` (boat is already encoded). GPU if on the bus, else `CUDA_VISIBLE_DEVICES=` (slow but fine).
- [ ] **Step 2: Pick** `benthic 6`, `ocean 4`, `beach 4`, `boat 3` with `build_golden_class.py <c> pick k`; look at each `candidates.png` and choose one thumb per cluster, avoiding near-turtle look-alikes that are actually turtles.
- [ ] **Step 3: Write `golden/reject/v1`** — a small script `build_reject.py` that merges the waves v4 items (copy thumbs + embeddings) with the picks, sets `"class": "reject"`, `"sort": "look"`, `"score_weight": 0`, no `score_range`, each item's `reason` = `"<kind>: claude pick (cluster centre)"`, no `label` field; same encoder as turtle v3 (`check_encoders` must pass). Copy into `~/proj/review_hybrid/golden/reject/v1`. README.txt in `golden/reject/` lists the counts per kind.
- [ ] **Step 4: Retire** `waves` and `boat` from both golden roots: `mkdir -p ~/proj/review/golden_retired && mv ~/proj/review/golden/{waves,boat} ~/proj/review/golden_retired/` and the same for `review_hybrid` into `~/proj/review_hybrid/golden_retired/`.
- [ ] **Step 5: Verify** both flights open headless: `QT_QPA_PLATFORM=offscreen` load a `ReviewSession` on `~/proj/review_hybrid/LAKE_20230502T1441` and `~/proj/review/LAKE_20230502T1441`; print classes (`turtle, ray, reject, shark`), and for the hybrid the first screen when the first reject ref is active: share of October labels in {benthic, ocean, beach, waves, boat} on that screen (expect most tiles non-animal).
- [ ] **Step 6: Push and post DONE** with branch head, the sync command `scripts/review-sync pull ~/review_hybrid`, and the GUI checks: reject row in the popup; picking a reject thumb re-sorts to non-animal tiles; red brush band; X between reject hunt and turtle; R + A on a turtle screen keeps the turtle sort; logs pinned to waves/boat must be moved aside.
